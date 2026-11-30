"""cuTile Python (cuda.tile) port of the fused sparse decode kernel in kernels.py, v2.

Same grid (row, kv head or 1 when head-fused, token split), same partial-softmax outputs or the direct
output with one split, same pool layouts. The Triton merge kernel and the un-rotation are reused.

v1 gathered every element with ct.gather (one load per element). v2 loads whole pool rows with
ct.load_advanced_indexing (a 1-D tile of row indices x a dense slice of the row), and unpacks:
  - NVFP4: natively (ct.unpack_from_bytes -> float4_e2m1fn -> float), or with the bit trick of the Triton kernel;
  - TurboQuant bit planes: shifts + ct.cat along a new last axis (the equivalent of tl.join), then the
    sign-magnitude polynomial codebook (coefficients passed as scalars).
Formats: bf16, fp8, nvfp4 (+ Hadamard: only q differs), tq2 / tq3 / tq4 (MSE, renorm is a scale only).

Needs the CUDA 13.1+ toolchain (`pip install cuda-tile[tileiras]`) and a driver >= r580.
"""

from __future__ import annotations

import numpy as np
import torch

import cuda.tile as ct

ConstInt = ct.Constant[int]
F_BF16, F_FP8, F_NVFP4, F_TQ = 0, 1, 2, 3


def _plane(arr, base, N: ConstInt, DIM: ConstInt, WIDTH: ConstInt):
    """Packed plane [pool rows, DIM*WIDTH/8] uint8 -> codes int32 [N, DIM]; element PER*c + j sits at bits
    WIDTH*j of byte c."""
    C = DIM * WIDTH // 8
    raw = ct.astype(ct.load_advanced_indexing(arr, (base, ct.Slice(0, C))), ct.int32)
    if WIDTH == 4:
        t = ct.cat((ct.reshape(raw & 15, (N, C, 1)), ct.reshape(raw >> 4, (N, C, 1))), 2)
    elif WIDTH == 2:
        a = ct.cat((ct.reshape(raw & 3, (N, C, 1)), ct.reshape((raw >> 2) & 3, (N, C, 1))), 2)
        b = ct.cat((ct.reshape((raw >> 4) & 3, (N, C, 1)), ct.reshape((raw >> 6) & 3, (N, C, 1))), 2)
        t = ct.cat((a, b), 2)
    else:
        a = ct.cat((ct.reshape(raw & 1, (N, C, 1)), ct.reshape((raw >> 1) & 1, (N, C, 1))), 2)
        b = ct.cat((ct.reshape((raw >> 2) & 1, (N, C, 1)), ct.reshape((raw >> 3) & 1, (N, C, 1))), 2)
        c = ct.cat((ct.reshape((raw >> 4) & 1, (N, C, 1)), ct.reshape((raw >> 5) & 1, (N, C, 1))), 2)
        e = ct.cat((ct.reshape((raw >> 6) & 1, (N, C, 1)), ct.reshape((raw >> 7) & 1, (N, C, 1))), 2)
        t = ct.cat((ct.cat((a, b), 2), ct.cat((c, e), 2)), 2)
    return ct.reshape(t, (N, DIM))


def _load_kv(a0, a1, sf, sc, c3, c2, c1, c0, base,
             N: ConstInt, DIM: ConstInt, FMT: ConstInt, BITS: ConstInt, NVU: ConstInt):
    """-> (vals [N, DIM] bfloat16, per-token scale [1, N] fp32)"""
    ones = ct.full((1, N), 1.0, dtype=np.float32)
    if FMT == 0:
        vals = ct.load_advanced_indexing(a0, (base, ct.Slice(0, DIM)))
        ts = ones
    elif FMT == 1:
        vals = ct.astype(ct.load_advanced_indexing(a0, (base, ct.Slice(0, DIM))), ct.bfloat16)
        ts = ones
    elif FMT == 2:
        if NVU == 0:  # hardware e2m1 conversion
            raw = ct.load_advanced_indexing(a0, (base, ct.Slice(0, DIM // 2)))
            f4 = ct.unpack_from_bytes(ct.reshape(raw, (N * DIM // 2,)), ct.float4_e2m1fn)
            e = ct.astype(ct.reshape(f4, (N, DIM)), ct.float32)
        else:  # exponent / mantissa bit placement, as the Triton FAST path
            n = _plane(a0, base, N, DIM, 4)
            e = ct.bitcast(((n & 7) << 22) | ((n & 8) << 28), ct.float32) * 8.507059173023462e37
        s = ct.astype(ct.load_advanced_indexing(sf, (base, ct.Slice(0, DIM // 16))), ct.float32)
        vals = ct.astype(ct.reshape(ct.reshape(e, (N, DIM // 16, 16)) * ct.reshape(s, (N, DIM // 16, 1)), (N, DIM)),
                         ct.bfloat16)
        ts = ones
    else:
        if BITS == 4:
            idx = _plane(a0, base, N, DIM, 4)
        elif BITS == 3:
            idx = _plane(a0, base, N, DIM, 2) | (_plane(a1, base, N, DIM, 1) << 2)
        else:
            idx = _plane(a0, base, N, DIM, 2)
        H = 1 << (BITS - 1)
        m = ct.astype(idx & (H - 1), ct.float32)
        v = ((c3 * m + c2) * m + c1) * m + c0
        vals = ct.astype(ct.where(idx >= H, -v, v), ct.bfloat16)
        ts = ct.reshape(ct.astype(ct.gather(sc, base), ct.float32), (1, N))
    return vals, ts


@ct.kernel
def _decode(q2d, ka0, ka1, ksf, ksc, va0, va1, vsf, vsc,
            req_to_token, req_indices, indices, seq_lens, part_o, part_ml, out2d,
            qk_scale: float, topk: int, tokens_per_split: int,
            kc3: float, kc2: float, kc1: float, kc0: float, vc3: float, vc2: float, vc1: float, vc0: float,
            HEADS: ConstInt, GROUP: ConstInt, GROUP_PAD: ConstInt, DIM: ConstInt, SPLITS: ConstInt,
            BLOCK_N: ConstInt, K_FMT: ConstInt, K_BITS: ConstInt, V_FMT: ConstInt, V_BITS: ConstInt,
            NVU: ConstInt, HF: ConstInt, DIRECT: ConstInt, OUT_F32: ConstInt):
    row = ct.bid(0)
    split = ct.bid(2)
    g = ct.arange(GROUP_PAD, dtype=np.int32)
    d = ct.arange(DIM, dtype=np.int32)
    if HF:
        NT = BLOCK_N * HEADS
        t = ct.arange(NT, dtype=np.int32)
        tok = t // HEADS
        kvh = t % HEADS
        gh = g // GROUP
        qh = g
        gm = g < HEADS * GROUP
    else:
        NT = BLOCK_N
        tok = ct.arange(BLOCK_N, dtype=np.int32)
        kvh = ct.bid(1)
        gh = g
        qh = kvh * GROUP + g
        gm = g < GROUP
    qrows = row * (HEADS * GROUP) + ct.minimum(qh, HEADS * GROUP - 1)
    q = ct.load_advanced_indexing(q2d, (qrows, ct.Slice(0, DIM)))
    length = ct.gather(seq_lens, row)
    req = ct.gather(req_indices, row)
    m_i = ct.full((GROUP_PAD, 1), -np.inf, dtype=np.float32)
    l_i = ct.full((GROUP_PAD, 1), 0.0, dtype=np.float32)
    acc = ct.full((GROUP_PAD, DIM), 0.0, dtype=np.float32)
    zero_s = ct.full((GROUP_PAD, NT), 0.0, dtype=np.float32)
    start = split * tokens_per_split
    for j in range(0, tokens_per_split // BLOCK_N):
        cols = start + j * BLOCK_N + tok
        pos = ct.gather(indices, (row, cols), mask=cols < topk, padding_value=-1)
        valid = (cols < topk) & (pos >= 0) & (pos < length)
        slots = ct.gather(req_to_token, (req, ct.where(valid, pos, 0)), mask=valid, padding_value=0)
        base = slots * HEADS + kvh
        k, ks = _load_kv(ka0, ka1, ksf, ksc, kc3, kc2, kc1, kc0, base, NT, DIM, K_FMT, K_BITS, NVU)
        s = ct.mma(q, ct.transpose(k), zero_s) * (ks * qk_scale)
        if HF:
            s = ct.where(valid[None, :] & (gh[:, None] == kvh[None, :]), s, -np.inf)
        else:
            s = ct.where(valid[None, :], s, -np.inf)
        m_new = ct.maximum(m_i, ct.max(s, axis=1, keepdims=True))
        m_safe = ct.where(m_new == -np.inf, 0.0, m_new)
        p = ct.exp2(s - m_safe)
        alpha = ct.exp2(m_i - m_safe)
        l_i = l_i * alpha + ct.sum(p, axis=1, keepdims=True)
        v, vs = _load_kv(va0, va1, vsf, vsc, vc3, vc2, vc1, vc0, base, NT, DIM, V_FMT, V_BITS, NVU)
        acc = ct.mma(ct.astype(p * vs, ct.bfloat16), v, acc * alpha)
        m_i = m_new
    if DIRECT:
        o = acc / ct.maximum(l_i, 1e-30)
        if OUT_F32:
            ct.scatter(out2d, (qrows[:, None], d[None, :]), o, mask=gm[:, None])
        else:
            ct.scatter(out2d, (qrows[:, None], d[None, :]), ct.astype(o, ct.bfloat16), mask=gm[:, None])
    else:
        oi = (row * (HEADS * GROUP) + qh) * SPLITS + split
        ct.scatter(part_o, (oi[:, None], d[None, :]), acc, mask=gm[:, None])
        ct.scatter(part_ml, oi * 2, ct.reshape(m_i, (GROUP_PAD,)), mask=gm)
        ct.scatter(part_ml, oi * 2 + 1, ct.reshape(l_i, (GROUP_PAD,)), mask=gm)


_DUMMY: dict = {}


def _dummy(dtype, shape, device):
    key = (dtype, shape, device)
    if key not in _DUMMY:
        _DUMMY[key] = torch.zeros(shape, dtype=dtype, device=device)
    return _DUMMY[key]


def supports(fmt) -> bool:
    return fmt.kind in ("bf16", "fp8", "nvfp4") or (fmt.kind == "tq" and not fmt.prod and not fmt.bits_odd and fmt.bits >= 2)


def _arrays(pool, dev):
    f = pool.fmt
    if not supports(f):
        raise NotImplementedError(f"cuTile port covers bf16 / fp8 / nvfp4(h) / tq2-4 (mse), not {f.name}")
    u8, f16 = torch.uint8, torch.float16
    a0 = pool.d0.view(-1, pool.d0.shape[-1])
    a1 = pool.d1.view(-1, pool.d1.shape[-1]) if f.kind == "tq" and f.bits == 3 else _dummy(u8, (1, 1), dev)
    sf = (pool.aux.view(-1, pool.aux.shape[-1]).view(torch.float8_e4m3fn) if f.kind == "nvfp4"
          else _dummy(torch.float8_e4m3fn, (1, 1), dev))
    sc = pool.aux.view(-1) if f.kind == "tq" else _dummy(f16, (1,), dev)
    coef = pool.cb[1 << f.bits: (1 << f.bits) + 4].tolist() if f.kind == "tq" else [0.0] * 4
    fmt_id = {"bf16": F_BF16, "fp8": F_FP8, "nvfp4": F_NVFP4, "tq": F_TQ}[f.kind]
    return (a0, a1, sf, sc), coef, fmt_id, f.bits


def launch(q_in, kpool, vpool, req_to_token, req_indices, topk_indices, seq_lens, part_o, part_ml, out,
           qk_scale, topk, tokens_per_split, heads, group, dim, splits, block_n, cfg) -> bool:
    """Returns True when the kernel wrote `out` itself (one split), else the caller merges the partials."""
    dev = q_in.device
    ka, kcoef, kf, kb = _arrays(kpool, dev)
    va, vcoef, vf, vb = _arrays(vpool, dev)
    hf = int(cfg.get("hf", 0))
    direct = splits == 1
    rows = q_in.shape[0]
    qh = heads * group
    group_pad = max(16, 1 << ((qh if hf else group) - 1).bit_length())
    ct.launch(
        torch.cuda.current_stream(), (rows, 1 if hf else heads, splits), _decode,
        (q_in.view(-1, dim), *ka, *va, req_to_token, req_indices, topk_indices, seq_lens,
         part_o.view(-1, dim) if not direct else _dummy(torch.float32, (1, dim), dev),
         part_ml.view(-1), out.view(-1, dim),
         float(qk_scale), int(topk), int(tokens_per_split), *map(float, kcoef), *map(float, vcoef),
         heads, group, group_pad, dim, splits, block_n, kf, kb, vf, vb,
         int(cfg.get("nvu", 0)), hf, int(direct), int(out.dtype == torch.float32)),
    )
    return direct
