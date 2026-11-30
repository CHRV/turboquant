"""TurboQuant reference (pure torch) + the other KV formats we compare against.

Everything here is the *spec* the Triton kernels in kernels.py are checked against.

TurboQuant (Zandieh et al. 2025), as implemented here:
  1. x [.., D] -> scale = ||x|| / sqrt(D)         (one fp16 per vector and head)
  2. y = (x / scale) @ R                         R = H diag(s) / sqrt(D), random orthogonal;
                                                 each y_i is ~ N(0, 1)
  3. idx = nearest Lloyd-Max level of N(0,1), b bits per coordinate (b = 2, 3, 4)
  4. x_hat = (cb[idx] * scale) @ R^T
Attention never needs x_hat: q.k = (q R).(k R), so the decode kernel works in the
rotated domain (q is rotated once per step, the output is rotated back once per step).

TurboQuant_prod for keys (unbiased inner products): (b-1)-bit MSE code + 1 QJL bit.
  residual r = y - cb[idx];  z = sign(r @ R2);  rnorm = ||r||
  <q, y> ~= <q_r, cb[idx]> + sqrt(pi/2) / sqrt(D) * rnorm * <q_r @ R2, z>     (q_r = q R)

Layouts (per slot and KV head; D = 256):
  tq b=4: plane4  [D/2]  bytes, element 2i in the low nibble
  tq b=3: plane2  [D/4]  bytes (element 4i+j at bits 2j), plane1 [D/8] bytes (element 8i+j at bit j)
          idx = plane2 | plane1 << 2
  tq b=2: plane2  [D/4]
  tq b=1: plane1  [D/8]
  scale fp16 [1]; prod keys add qjl [D/8] bytes (bit set = z >= 0) and rnorm fp16 [1]
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

DIM = 256
SQRT_HALF_PI = math.sqrt(math.pi / 2.0)


# --- Lloyd-Max codebooks for N(0,1) -------------------------------------------------------


def _phi(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _Phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def lloyd_max_gaussian(bits: int, iters: int = 400) -> list[float]:
    """Optimal 2^bits-level scalar quantizer for N(0,1): sorted levels, symmetric."""
    n = 1 << bits
    c = [(-3.0 + 6.0 * (i + 0.5) / n) for i in range(n)]
    for _ in range(iters):
        t = [-math.inf] + [(c[i] + c[i + 1]) / 2 for i in range(n - 1)] + [math.inf]
        for i in range(n):
            lo, hi = t[i], t[i + 1]
            p = _Phi(hi) - _Phi(lo)
            ph_lo = 0.0 if lo == -math.inf else _phi(lo)
            ph_hi = 0.0 if hi == math.inf else _phi(hi)
            c[i] = (ph_lo - ph_hi) / max(p, 1e-300)
    return c


_CB_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}


def codebook(bits: int, device="cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """(levels [2^b], decision boundaries [2^b - 1]) as float32."""
    if bits not in _CB_CACHE:
        c = lloyd_max_gaussian(bits)
        b = [(c[i] + c[i + 1]) / 2 for i in range(len(c) - 1)]
        _CB_CACHE[bits] = (torch.tensor(c, dtype=torch.float32), torch.tensor(b, dtype=torch.float32))
    c, b = _CB_CACHE[bits]
    return c.to(device), b.to(device)


def poly_coeffs(bits: int) -> list[float]:
    """[c3, c2, c1, c0] of the polynomial through the positive Lloyd-Max levels, magnitude index m = 0..2^(b-1)-1:
    exact for 2 bit (linear) and 3 bit (cubic), 1% MSE above optimal for 4 bit (cubic). The decoder then needs three
    FMAs per value instead of a table or a chain of selects."""
    lv = np.array(lloyd_max_gaussian(bits))
    mags = lv[len(lv) // 2 :]
    c = np.polyfit(np.arange(len(mags)), mags, min(3, len(mags) - 1))
    return [0.0] * (4 - len(c)) + [float(v) for v in c]


def code_table(bits: int, device="cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """Sign-magnitude labeling of the codebook: code c = (sign << (b-1)) | m, value = (+-) poly(m).
    Returns (value of every code [2^b], decision bounds between consecutive magnitudes [2^(b-1) - 1]).
    The labeling is free; this one makes the decode a polynomial in m plus a sign flip (the E2M1 shape)."""
    c = poly_coeffs(bits)
    m = torch.arange(1 << (bits - 1), dtype=torch.float64)
    mags = (((c[0] * m + c[1]) * m + c[2]) * m + c[3]).to(torch.float32)
    return torch.cat([mags, -mags]).to(device), ((mags[:-1] + mags[1:]) / 2).to(device)


def kernel_table(bits: int, device="cpu") -> torch.Tensor:
    """What the kernels read: [value by code (2^b) | c3 c2 c1 c0]."""
    return torch.cat([code_table(bits, device)[0], torch.tensor(poly_coeffs(bits), dtype=torch.float32, device=device)])


def sm_codes(y: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor]:
    """-> (code, reconstructed value) of y under the sign-magnitude labeling."""
    table, pb = code_table(bits, y.device)
    m = (y.abs()[..., None] > pb).sum(-1)
    code = m + (y < 0).to(torch.int64) * (len(table) // 2)
    return code, table[code]


# --- rotations ------------------------------------------------------------------------------


def hadamard(n: int) -> torch.Tensor:
    assert n & (n - 1) == 0
    h = torch.ones(1, 1, dtype=torch.float64)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h


def rotation(dim: int, seed: int, device="cpu") -> torch.Tensor:
    """Random orthogonal R = diag(s) H / sqrt(dim) (row convention: y = x @ R). Entries are
    +-1/sqrt(dim): exact in bf16 when dim is a power of 4 (dim = 256 -> +-1/16)."""
    g = torch.Generator().manual_seed(seed)
    s = (torch.randint(0, 2, (dim,), generator=g) * 2 - 1).to(torch.float64)
    r = (s[:, None] * hadamard(dim)) / math.sqrt(dim)
    return r.to(torch.float32).to(device)


# --- formats ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Fmt:
    name: str
    kind: str  # bf16 | fp8 | nvfp4 | tq
    bits: int = 0  # tq: bits per coordinate of the MSE code
    prod: bool = False  # tq keys: (bits) MSE bits + 1 QJL bit
    renorm: bool = False  # tq: scale so that ||x_hat|| == ||x||
    bits_odd: int = 0  # tq: bits of the second half of the coordinates when they differ from the first (3.5 bit = 4 / 3)
    hadamard: bool = False  # nvfp4: quantize x @ R instead of x

    @property
    def rotated(self) -> bool:
        """Stored in the rotated domain: the decode kernel rotates q and un-rotates the output."""
        return self.kind == "tq" or self.hadamard

    def bytes_per_vector(self, dim: int = DIM) -> float:
        if self.kind == "bf16":
            return 2 * dim
        if self.kind == "fp8":
            return dim
        if self.kind == "nvfp4":
            return dim / 2 + dim / 16
        b = (self.bits + (self.bits_odd or self.bits)) * dim / 16 + 2
        return b + (dim / 8 + 2 if self.prod else 0)

    def bits_per_value(self, dim: int = DIM) -> float:
        return 8 * self.bytes_per_vector(dim) / dim


BF16 = Fmt("bf16", "bf16")
FP8 = Fmt("fp8", "fp8")
NVFP4 = Fmt("nvfp4", "nvfp4")
NVFP4H = Fmt("nvfp4h", "nvfp4", hadamard=True)


def TQ(bits: int, prod: bool = False, renorm: bool = False, bits_odd: int = 0) -> Fmt:
    name = f"tq{'p' if prod else ''}{bits}{'r' if renorm else ''}"
    if bits_odd:
        assert (bits, bits_odd) == (4, 3) and not prod, "only the 4/3 split (3.5 bit) is implemented"
        name = f"tq3.5{'r' if renorm else ''}"
    return Fmt(name, "tq", bits, prod, renorm, bits_odd)


TQ35 = TQ(4, bits_odd=3)
ALL_FORMATS = {f.name: f for f in [BF16, FP8, NVFP4, NVFP4H, TQ35, TQ(4, renorm=True, bits_odd=3)] + [TQ(b) for b in (2, 3, 4)]
               + [TQ(b, prod=True) for b in (1, 2, 3)] + [TQ(b, renorm=True) for b in (2, 3, 4)]}


# --- reference quantizers (return a dict of packed tensors; dequant returns fp32 [.., D]) -----


def _pack(idx: torch.Tensor, width: int) -> torch.Tensor:
    """idx [.., D] ints < 2^width -> uint8 [.., D*width/8], element j of a byte at bits width*j."""
    per = 8 // width
    v = idx.reshape(*idx.shape[:-1], idx.shape[-1] // per, per).to(torch.int32)
    shifts = torch.arange(per, device=idx.device, dtype=torch.int32) * width
    return (v << shifts).sum(-1).to(torch.uint8)


def _unpack(packed: torch.Tensor, width: int) -> torch.Tensor:
    per = 8 // width
    shifts = torch.arange(per, device=packed.device, dtype=torch.int32) * width
    v = (packed.to(torch.int32)[..., None] >> shifts) & ((1 << width) - 1)
    return v.reshape(*packed.shape[:-1], packed.shape[-1] * per)


def pack_planes(idx: torch.Tensor, bits: int) -> list[torch.Tensor]:
    if bits == 4:
        return [_pack(idx, 4)]
    if bits == 3:
        return [_pack(idx & 3, 2), _pack(idx >> 2, 1)]
    if bits == 2:
        return [_pack(idx, 2)]
    if bits == 1:
        return [_pack(idx, 1)]
    raise ValueError(bits)


def unpack_planes(planes: list[torch.Tensor], bits: int) -> torch.Tensor:
    if bits == 4:
        return _unpack(planes[0], 4)
    if bits == 3:
        return _unpack(planes[0], 2) | (_unpack(planes[1], 1) << 2)
    if bits == 2:
        return _unpack(planes[0], 2)
    return _unpack(planes[0], 1)


def tq_quantize(x: torch.Tensor, fmt: Fmt, R: torch.Tensor, R2: torch.Tensor | None = None) -> dict:
    """x [.., D] (bf16/fp32). Returns planes (list of uint8), scale fp16 [..], and for prod keys qjl, rnorm."""
    dim = x.shape[-1]
    xf = x.float()
    scale = xf.norm(dim=-1, keepdim=True) / math.sqrt(dim)
    y = (xf / scale.clamp_min(1e-30)) @ R
    if fmt.bits_odd:  # first half of the rotated coordinates at `bits`, second half at `bits_odd` (they are exchangeable)
        h = y.shape[-1] // 2
        ie, ye = sm_codes(y[..., :h], fmt.bits)
        io, yo = sm_codes(y[..., h:], fmt.bits_odd)
        yh = torch.cat([ye, yo], -1)
        out = {"planes": pack_planes(ie, fmt.bits) + pack_planes(io, fmt.bits_odd)}
    else:
        idx, yh = sm_codes(y, fmt.bits)
        out = {"planes": pack_planes(idx, fmt.bits)}
    if fmt.renorm:
        scale = scale * math.sqrt(dim) / yh.norm(dim=-1, keepdim=True).clamp_min(1e-30)
    out["scale"] = scale.squeeze(-1).to(torch.float16)
    if fmt.prod:
        assert R2 is not None
        r = y - yh
        out["rnorm"] = r.norm(dim=-1).to(torch.float16)
        out["qjl"] = _pack((r @ R2 >= 0).to(torch.int32), 1)
    return out


def tq_dequant_rot(q: dict, fmt: Fmt) -> torch.Tensor:
    """Rotated-domain dequantization: cb[idx] * scale  [.., D] fp32 (what the decode kernel multiplies)."""
    dev = q["scale"].device
    cb, _ = code_table(fmt.bits, dev)
    if fmt.bits_odd:
        cbo, _ = code_table(fmt.bits_odd, dev)
        ne = 2 if fmt.bits == 3 else 1
        ie = unpack_planes(q["planes"][:ne], fmt.bits)
        io = unpack_planes(q["planes"][ne:], fmt.bits_odd)
        vals = torch.cat([cb[ie.long()], cbo[io.long()]], -1)
        return vals * q["scale"].float()[..., None]
    idx = unpack_planes(q["planes"], fmt.bits)
    return cb[idx.long()] * q["scale"].float()[..., None]


def tq_dequant(q: dict, fmt: Fmt, R: torch.Tensor) -> torch.Tensor:
    return tq_dequant_rot(q, fmt) @ R.T


def tq_prod_logit_term(q: dict, fmt: Fmt, q2: torch.Tensor) -> torch.Tensor:
    """QJL correction to <q_r, y_hat * scale> for query q2 = (q R) @ R2 : same shape rule as the kernel.
    q2 [.., D] broadcastable against keys [.., D]; returns the extra logit per key."""
    z = _unpack(q["qjl"], 1).float() * 2 - 1
    coef = q["scale"].float() * q["rnorm"].float() * SQRT_HALF_PI / math.sqrt(z.shape[-1])
    return (z * q2).sum(-1) * coef


# NVFP4: global scale 1 (as in the production KV path), block scale E4M3, block 16.
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
E2M1_BOUNDS = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])


def nvfp4_quantize(x: torch.Tensor) -> dict:
    xf = x.float()
    blocks = xf.reshape(*xf.shape[:-1], xf.shape[-1] // 16, 16)
    sf = (blocks.abs().amax(-1) / 6.0).clamp(max=448.0).to(torch.float8_e4m3fn)
    sff = sf.float()
    scaled = blocks / sff.clamp_min(1e-30)[..., None]
    mag = (scaled.abs()[..., None] >= E2M1_BOUNDS.to(x.device)).sum(-1)
    nib = mag + ((scaled < 0).to(torch.int64) << 3)
    return {"data": _pack(nib.reshape(*xf.shape), 4), "sf": sf.view(torch.uint8)}


def nvfp4_dequant(q: dict) -> torch.Tensor:
    nib = _unpack(q["data"], 4)
    mag = E2M1.to(nib.device)[(nib & 7).long()]
    val = torch.where((nib & 8) != 0, -mag, mag)
    sf = q["sf"].view(torch.float8_e4m3fn).float()
    return (val.reshape(*val.shape[:-1], -1, 16) * sf[..., None]).reshape(val.shape)


def fp8_quantize(x: torch.Tensor) -> dict:
    return {"data": x.float().clamp(-448, 448).to(torch.float8_e4m3fn)}


def roundtrip(x: torch.Tensor, fmt: Fmt, R: torch.Tensor, R2: torch.Tensor | None = None) -> torch.Tensor:
    """Dequantized x_hat [.., D] fp32 in the original domain (for MSE statistics)."""
    if fmt.kind == "bf16":
        return x.float()
    if fmt.kind == "fp8":
        return fp8_quantize(x)["data"].float()
    if fmt.kind == "nvfp4":
        if fmt.hadamard:
            return nvfp4_dequant(nvfp4_quantize(x.float() @ R)) @ R.T
        return nvfp4_dequant(nvfp4_quantize(x))
    return tq_dequant(tq_quantize(x, fmt, R, R2), fmt, R)
