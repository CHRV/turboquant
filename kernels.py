"""Triton kernels: quantize (write path) and fused sparse-attention decode (read path) for the
KV formats in tq.py, with the same grid/merge structure as the production NVFP4 kernel
of the SGLang QSA integration (not included in this repo; `prod_config` in bench.py reproduces it as a configuration of the kernels here).

One decode kernel serves every format (constexpr K_FMT / V_FMT), so the loop, the softmax and the
launch shape are identical and only the per-token dequantization differs.

TurboQuant decode runs in the rotated domain: q is rotated once per step (q @ R), K and V are read
as codebook values, and the output is rotated back (out @ R^T). The V un-rotation is a fixed
linear map per head, so a deployment folds it into o_proj for free; `unrotate=False` times that case.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

import tq as T

F_BF16, F_FP8, F_NVFP4, F_TQ = 0, 1, 2, 3
SQRT_HALF_PI = tl.constexpr(math.sqrt(math.pi / 2.0))  # jit code may only capture constexpr globals
LOG2E = 1.4426950408889634
# The Triton 3.8 CPU interpreter computes bf16 tl.dot wrongly; TQ_FP32_DOT=1 makes the local smoke test use fp32 dots.
DOT = tl.constexpr(tl.float32 if os.environ.get("TQ_FP32_DOT") else tl.bfloat16)


# --- device helpers -------------------------------------------------------------------------


@triton.jit
def _e2m1(n, FAST: tl.constexpr):
    """E2M1 nibble (0..15) -> fp32. FAST places (exp2, mant1) straight into an fp32 exponent / mantissa field:
    the bit pattern is 2^(e-127) * (1 + m/2) for e >= 1 and m * 2^-127 for e = 0, so a multiply by 2^126 gives
    exactly 2^(e-1) * (1 + m/2) and m * 0.5. The default is the exp2 formulation of the production kernel."""
    if FAST:
        n = n.to(tl.int32)
        bits = ((n & 7) << 22) | ((n & 8) << 28)
        return bits.to(tl.float32, bitcast=True) * 8.507059173023462e37  # 2^126
    else:
        mag = n & 7
        e = (mag >> 1).to(tl.float32)
        m = (mag & 1).to(tl.float32)
        val = tl.where(mag < 2, m * 0.5, (1.0 + 0.5 * m) * tl.exp2(e - 1.0))
        return tl.where((n & 8) != 0, -val, val)


@triton.jit
def _dequant_nvfp4(data_ptr, sf_ptr, base, valid, DIM: tl.constexpr, BLOCK_N: tl.constexpr, UNPACK: tl.constexpr,
                   FAST: tl.constexpr):
    if UNPACK == 0:  # production layout trick: join low/high nibbles (mis-compiles on Triton 3.5 / sm_120)
        half = tl.arange(0, DIM // 2)
        raw = tl.load(data_ptr + base[:, None] * (DIM // 2) + half[None, :], mask=valid[:, None], other=0)
        lo = _e2m1(raw & 0xF, FAST)
        hi = _e2m1(raw >> 4, FAST)
        vals = tl.reshape(tl.join(lo, hi), (BLOCK_N, DIM))
        g = tl.arange(0, DIM // 16)
        sf = tl.load(sf_ptr + base[:, None] * (DIM // 16) + g[None, :], mask=valid[:, None], other=0)
        scale = sf.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        vals = tl.reshape(vals, (BLOCK_N, DIM // 16, 16)) * scale[:, :, None]
        return tl.reshape(vals, (BLOCK_N, DIM))
    else:  # one byte load per element, no join / reshape
        d = tl.arange(0, DIM)
        raw = tl.load(data_ptr + base[:, None] * (DIM // 2) + (d // 2)[None, :], mask=valid[:, None], other=0).to(tl.int32)
        vals = _e2m1((raw >> ((d % 2) * 4)[None, :]) & 15, FAST)
        sf = tl.load(sf_ptr + base[:, None] * (DIM // 16) + (d // 16)[None, :], mask=valid[:, None], other=0)
        return vals * sf.to(tl.float8e4nv, bitcast=True).to(tl.float32)


@triton.jit
def _bits1(base, valid, DIM: tl.constexpr, BLOCK_N: tl.constexpr, UNPACK: tl.constexpr, ptr):
    """1-bit plane [DIM/8 bytes per row] -> int32 [BLOCK_N, DIM] of 0/1 (element 8i+j at bit j)."""
    if UNPACK == 0:
        c = tl.arange(0, DIM // 8)
        r = tl.load(ptr + base[:, None] * (DIM // 8) + c[None, :], mask=valid[:, None], other=0).to(tl.int32)
        w = tl.join(
            tl.join(tl.join(r & 1, (r >> 4) & 1), tl.join((r >> 2) & 1, (r >> 6) & 1)),
            tl.join(tl.join((r >> 1) & 1, (r >> 5) & 1), tl.join((r >> 3) & 1, (r >> 7) & 1)),
        )
        return tl.reshape(w, (BLOCK_N, DIM))
    else:
        d = tl.arange(0, DIM)
        r = tl.load(ptr + base[:, None] * (DIM // 8) + (d // 8)[None, :], mask=valid[:, None], other=0).to(tl.int32)
        return (r >> (d % 8)[None, :]) & 1


@triton.jit
def _bits2(base, valid, DIM: tl.constexpr, BLOCK_N: tl.constexpr, UNPACK: tl.constexpr, ptr):
    """2-bit plane [DIM/4 bytes per row] -> int32 [BLOCK_N, DIM] in 0..3."""
    if UNPACK == 0:
        c = tl.arange(0, DIM // 4)
        r = tl.load(ptr + base[:, None] * (DIM // 4) + c[None, :], mask=valid[:, None], other=0).to(tl.int32)
        w = tl.join(tl.join(r & 3, (r >> 4) & 3), tl.join((r >> 2) & 3, (r >> 6) & 3))
        return tl.reshape(w, (BLOCK_N, DIM))
    else:
        d = tl.arange(0, DIM)
        r = tl.load(ptr + base[:, None] * (DIM // 4) + (d // 4)[None, :], mask=valid[:, None], other=0).to(tl.int32)
        return (r >> ((d % 4) * 2)[None, :]) & 3


@triton.jit
def _bits4(base, valid, DIM: tl.constexpr, BLOCK_N: tl.constexpr, UNPACK: tl.constexpr, ptr):
    if UNPACK == 0:
        c = tl.arange(0, DIM // 2)
        r = tl.load(ptr + base[:, None] * (DIM // 2) + c[None, :], mask=valid[:, None], other=0).to(tl.int32)
        return tl.reshape(tl.join(r & 15, r >> 4), (BLOCK_N, DIM))
    else:
        d = tl.arange(0, DIM)
        r = tl.load(ptr + base[:, None] * (DIM // 2) + (d // 2)[None, :], mask=valid[:, None], other=0).to(tl.int32)
        return (r >> ((d % 2) * 4)[None, :]) & 15


@triton.jit
def _tq_indices(p0, p1, base, valid, DIM: tl.constexpr, BLOCK_N: tl.constexpr, BITS: tl.constexpr,
                UNPACK: tl.constexpr):
    if BITS == 4:
        idx = _bits4(base, valid, DIM, BLOCK_N, UNPACK, p0)
    elif BITS == 3:
        idx = _bits2(base, valid, DIM, BLOCK_N, UNPACK, p0) | (_bits1(base, valid, DIM, BLOCK_N, UNPACK, p1) << 2)
    elif BITS == 2:
        idx = _bits2(base, valid, DIM, BLOCK_N, UNPACK, p0)
    else:
        idx = _bits1(base, valid, DIM, BLOCK_N, UNPACK, p0)
    return idx


@triton.jit
def _lookup(cb_ptr, idx, BITS: tl.constexpr, LUT: tl.constexpr):
    """Value of a sign-magnitude code. cb_ptr = [value by code (2^b) | c3 c2 c1 c0].
    LUT 0: gather from the table; 1: select chain over the 2^(b-1) magnitudes + sign flip;
    3: polynomial in the magnitude index (3 FMAs) + sign flip; 2: ablation only (wrong numbers), no table."""
    H: tl.constexpr = 1 << (BITS - 1)
    if LUT == 0:
        return tl.load(cb_ptr + idx)
    elif LUT == 2:
        return idx.to(tl.float32) * 0.25
    elif LUT == 3:
        m = (idx & (H - 1)).to(tl.float32)
        c3 = tl.load(cb_ptr + 2 * H)
        c2 = tl.load(cb_ptr + 2 * H + 1)
        c1 = tl.load(cb_ptr + 2 * H + 2)
        c0 = tl.load(cb_ptr + 2 * H + 3)
        v = ((c3 * m + c2) * m + c1) * m + c0
        return tl.where(idx >= H, -v, v)
    else:
        m = idx & (H - 1)
        v = tl.zeros(idx.shape, tl.float32) + tl.load(cb_ptr)
        for i in tl.static_range(1, H):
            v = tl.where(m >= i, tl.load(cb_ptr + i), v)
        return tl.where(idx >= H, -v, v)


@triton.jit
def _load_f16(ptr, idx, mask):
    """fp16 gather as a 4-byte load of the word that holds it: Triton 3.5 pipelines a 2-byte gather into a
    cp.async it cannot lower (head-fused layout). Same bytes from DRAM; with 2 heads the word is the token's pair."""
    w = tl.load(ptr.to(tl.pointer_type(tl.int32)) + (idx >> 1), mask=mask, other=0)
    h = (w >> ((idx & 1) * 16).to(tl.int32)) & 0xFFFF
    return h.to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)


@triton.jit
def _load_kv(d0, d1, aux, cb, slots, kv_head, valid,
             HEADS: tl.constexpr, DIM: tl.constexpr, BLOCK_N: tl.constexpr,
             FMT: tl.constexpr, BITS: tl.constexpr, LUT: tl.constexpr, UNPACK: tl.constexpr):
    """-> (vals [BLOCK_N, DIM] fp32, per-token scale [BLOCK_N] fp32). TQ keeps the scale apart so the
    kernel applies it on the [G, N] logits / probabilities instead of the [N, D] tile."""
    base = slots.to(tl.int64) * HEADS + kv_head
    if FMT <= 1:
        d = tl.arange(0, DIM)
        vals = tl.load(d0 + base[:, None] * DIM + d[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
        ts = tl.full((BLOCK_N,), 1.0, tl.float32)
    elif FMT == 2:
        vals = _dequant_nvfp4(d0, aux, base, valid, DIM, BLOCK_N, UNPACK, LUT == 1)
        ts = tl.full((BLOCK_N,), 1.0, tl.float32)
    else:
        idx = _tq_indices(d0, d1, base, valid, DIM, BLOCK_N, BITS, UNPACK)
        vals = _lookup(cb, idx, BITS, LUT)
        ts = _load_f16(aux, base, valid)
    return vals, ts


# --- fused sparse decode ----------------------------------------------------------------------


@triton.jit
def _tile_layout(HF: tl.constexpr, HEADS: tl.constexpr, GROUP: tl.constexpr, GROUP_PAD: tl.constexpr,
                 BLOCK_N: tl.constexpr):
    """Rows of the q tile and of the K/V tile for one program.
    Per head (HF=0): q rows = the GROUP query heads of kv head program_id(1); KV rows = BLOCK_N tokens of that head.
    Head-fused (HF=1): q rows = all HEADS*GROUP query heads; KV rows = BLOCK_N tokens x HEADS heads (token-major,
    so a token's heads are adjacent in the pool and in the tile), and each q row only sees its own kv head's columns.
    -> (q head index [GROUP_PAD], q row mask, token offset of each KV row, kv head of each KV row, kv head of each q row)"""
    g = tl.arange(0, GROUP_PAD)
    if HF:
        t = tl.arange(0, BLOCK_N * HEADS)
        qh, g_mask, tok, kvh, gh = g, g < HEADS * GROUP, t // HEADS, t % HEADS, g // GROUP
    else:
        kv_head = tl.program_id(1)
        qh, g_mask, tok, kvh, gh = kv_head * GROUP + g, g < GROUP, tl.arange(0, BLOCK_N), kv_head, kv_head
    return qh, g_mask, tok, kvh, gh


@triton.jit
def _finish(acc, m_i, l_i, qh, g_mask, row, split, part_o, part_ml, out_ptr, out_stride_row,
            HEADS: tl.constexpr, GROUP: tl.constexpr, DIM: tl.constexpr, SPLITS: tl.constexpr, DIRECT: tl.constexpr):
    """DIRECT (one split): the program owns the whole row, so it normalizes and writes the output itself (no merge)."""
    d = tl.arange(0, DIM)
    if DIRECT:
        o = acc / tl.maximum(l_i, 1e-30)[:, None]
        tl.store(out_ptr + row * out_stride_row + qh[:, None] * DIM + d[None, :], o.to(out_ptr.dtype.element_ty),
                 mask=g_mask[:, None])
    else:
        base_o = (row * (HEADS * GROUP) + qh) * SPLITS + split
        tl.store(part_o + base_o[:, None] * DIM + d[None, :], acc, mask=g_mask[:, None])
        tl.store(part_ml + base_o * 2, m_i, mask=g_mask)
        tl.store(part_ml + base_o * 2 + 1, l_i, mask=g_mask)


@triton.jit
def _decode_kernel(
    q_ptr, q2_ptr,
    k0, k1, kaux, kaux2, kqjl, cb_k,
    v0, v1, vaux, cb_v,
    req_to_token, req_indices, indices, seq_lens,
    part_o, part_ml, out_ptr,
    qk_scale, topk, tokens_per_split,
    q_stride_row, req_stride, idx_stride, out_stride_row,
    HEADS: tl.constexpr, GROUP: tl.constexpr, GROUP_PAD: tl.constexpr, DIM: tl.constexpr,
    SPLITS: tl.constexpr, BLOCK_N: tl.constexpr,
    K_FMT: tl.constexpr, K_BITS: tl.constexpr, K_PROD: tl.constexpr,
    V_FMT: tl.constexpr, V_BITS: tl.constexpr, LUT: tl.constexpr, UNPACK: tl.constexpr,
    HF: tl.constexpr, DIRECT: tl.constexpr,
):
    row = tl.program_id(0)
    split = tl.program_id(2)
    NT: tl.constexpr = BLOCK_N * HEADS if HF else BLOCK_N
    qh, g_mask, tok, kvh, gh = _tile_layout(HF, HEADS, GROUP, GROUP_PAD, BLOCK_N)
    d = tl.arange(0, DIM)
    qoff = row * q_stride_row + qh[:, None] * DIM + d[None, :]
    q = tl.load(q_ptr + qoff, mask=g_mask[:, None], other=0.0).to(DOT)
    if K_PROD:
        q2 = tl.load(q2_ptr + qoff, mask=g_mask[:, None], other=0.0).to(DOT)
    length = tl.load(seq_lens + row)
    req = tl.load(req_indices + row)
    m_i = tl.full((GROUP_PAD,), float("-inf"), tl.float32)
    l_i = tl.zeros((GROUP_PAD,), tl.float32)
    acc = tl.zeros((GROUP_PAD, DIM), tl.float32)
    start = split * tokens_per_split
    for off in range(start, start + tokens_per_split, BLOCK_N):
        cols = off + tok
        pos = tl.load(indices + row * idx_stride + cols, mask=cols < topk, other=-1)
        valid = (cols < topk) & (pos >= 0) & (pos < length)
        slots = tl.load(req_to_token + req * req_stride + tl.where(valid, pos, 0), mask=valid, other=0)
        k, ks = _load_kv(k0, k1, kaux, cb_k, slots, kvh, valid, HEADS, DIM, NT,
                         K_FMT, K_BITS, LUT, UNPACK)
        s = tl.dot(q, tl.trans(k.to(DOT))) * ks[None, :]
        if K_PROD:
            base = slots.to(tl.int64) * HEADS + kvh
            sgn = (_bits1(base, valid, DIM, NT, UNPACK, kqjl) * 2 - 1).to(DOT)
            rn = _load_f16(kaux2, base, valid)
            coef = ks * rn * (SQRT_HALF_PI / (DIM ** 0.5))
            s = s + tl.dot(q2, tl.trans(sgn)) * coef[None, :]
        s = s * qk_scale
        if HF:
            s = tl.where(valid[None, :] & (gh[:, None] == kvh[None, :]), s, float("-inf"))
        else:
            s = tl.where(valid[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp2(s - m_safe[:, None])
        alpha = tl.exp2(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(p, 1)
        v, vs = _load_kv(v0, v1, vaux, cb_v, slots, kvh, valid, HEADS, DIM, NT,
                         V_FMT, V_BITS, LUT, UNPACK)
        acc = acc * alpha[:, None] + tl.dot((p * vs[None, :]).to(DOT), v.to(DOT))
        m_i = m_new
    _finish(acc, m_i, l_i, qh, g_mask, row, split, part_o, part_ml, out_ptr, out_stride_row,
            HEADS, GROUP, DIM, SPLITS, DIRECT)


@triton.jit
def _decode_kernel_h(
    q_ptr, k0, k1, k2, kaux, cb_k, v0, v1, v2, vaux, cb_v,
    req_to_token, req_indices, indices, seq_lens,
    part_o, part_ml, out_ptr,
    qk_scale, topk, tokens_per_split,
    q_stride_row, req_stride, idx_stride, out_stride_row,
    HEADS: tl.constexpr, GROUP: tl.constexpr, GROUP_PAD: tl.constexpr, DIM: tl.constexpr,
    SPLITS: tl.constexpr, BLOCK_N: tl.constexpr, LUT: tl.constexpr, UNPACK: tl.constexpr,
    HF: tl.constexpr, DIRECT: tl.constexpr,
):
    """TurboQuant 3.5 bit for K and V: coordinates [0, D/2) are 4-bit codes (p0), [D/2, D) are 3-bit codes
    (p1 = 2-bit plane, p2 = 1-bit plane). The two halves are separate tiles (two dots over D/2, two
    accumulators), so nothing has to be re-interleaved."""
    HD: tl.constexpr = DIM // 2
    NT: tl.constexpr = BLOCK_N * HEADS if HF else BLOCK_N
    row = tl.program_id(0)
    split = tl.program_id(2)
    qh, g_mask, tok, kvh, gh = _tile_layout(HF, HEADS, GROUP, GROUP_PAD, BLOCK_N)
    dh = tl.arange(0, HD)
    qoff = row * q_stride_row + qh[:, None] * DIM + dh[None, :]
    qa = tl.load(q_ptr + qoff, mask=g_mask[:, None], other=0.0).to(DOT)
    qb = tl.load(q_ptr + qoff + HD, mask=g_mask[:, None], other=0.0).to(DOT)
    length = tl.load(seq_lens + row)
    req = tl.load(req_indices + row)
    m_i = tl.full((GROUP_PAD,), float("-inf"), tl.float32)
    l_i = tl.zeros((GROUP_PAD,), tl.float32)
    acc_a = tl.zeros((GROUP_PAD, HD), tl.float32)
    acc_b = tl.zeros((GROUP_PAD, HD), tl.float32)
    start = split * tokens_per_split
    for off in range(start, start + tokens_per_split, BLOCK_N):
        cols = off + tok
        pos = tl.load(indices + row * idx_stride + cols, mask=cols < topk, other=-1)
        valid = (cols < topk) & (pos >= 0) & (pos < length)
        slots = tl.load(req_to_token + req * req_stride + tl.where(valid, pos, 0), mask=valid, other=0)
        base = slots.to(tl.int64) * HEADS + kvh
        ka = _lookup(cb_k, _bits4(base, valid, HD, NT, UNPACK, k0), 4, LUT)
        kb = _lookup(cb_k + 20, _bits2(base, valid, HD, NT, UNPACK, k1)
                     | (_bits1(base, valid, HD, NT, UNPACK, k2) << 2), 3, LUT)
        ks = _load_f16(kaux, base, valid)
        s = (tl.dot(qa, tl.trans(ka.to(DOT))) + tl.dot(qb, tl.trans(kb.to(DOT)))) * ks[None, :] * qk_scale
        if HF:
            s = tl.where(valid[None, :] & (gh[:, None] == kvh[None, :]), s, float("-inf"))
        else:
            s = tl.where(valid[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp2(s - m_safe[:, None])
        alpha = tl.exp2(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(p, 1)
        va = _lookup(cb_v, _bits4(base, valid, HD, NT, UNPACK, v0), 4, LUT)
        vb = _lookup(cb_v + 20, _bits2(base, valid, HD, NT, UNPACK, v1)
                     | (_bits1(base, valid, HD, NT, UNPACK, v2) << 2), 3, LUT)
        vs = _load_f16(vaux, base, valid)
        pv = (p * vs[None, :]).to(DOT)
        acc_a = acc_a * alpha[:, None] + tl.dot(pv, va.to(DOT))
        acc_b = acc_b * alpha[:, None] + tl.dot(pv, vb.to(DOT))
        m_i = m_new
    if DIRECT:
        inv = 1.0 / tl.maximum(l_i, 1e-30)
        o_ptr = out_ptr + row * out_stride_row + qh[:, None] * DIM + dh[None, :]
        tl.store(o_ptr, (acc_a * inv[:, None]).to(out_ptr.dtype.element_ty), mask=g_mask[:, None])
        tl.store(o_ptr + HD, (acc_b * inv[:, None]).to(out_ptr.dtype.element_ty), mask=g_mask[:, None])
    else:
        base_o = (row * (HEADS * GROUP) + qh) * SPLITS + split
        tl.store(part_o + base_o[:, None] * DIM + dh[None, :], acc_a, mask=g_mask[:, None])
        tl.store(part_o + base_o[:, None] * DIM + HD + dh[None, :], acc_b, mask=g_mask[:, None])
        tl.store(part_ml + base_o * 2, m_i, mask=g_mask)
        tl.store(part_ml + base_o * 2 + 1, l_i, mask=g_mask)


@triton.jit
def _cvt_e2m1x2(raw):
    """uint8 holding two E2M1 values -> uint32 holding them as f16x2 (low nibble in the low half), with the
    Blackwell conversion instruction (one cvt per byte, as CUTLASS does)."""
    return tl.inline_asm_elementwise(
        asm="""{
        .reg .b8 b0, b1, b2, b3;
        mov.b32 {b0, b1, b2, b3}, $4;
        cvt.rn.f16x2.e2m1x2 $0, b0;
        cvt.rn.f16x2.e2m1x2 $1, b1;
        cvt.rn.f16x2.e2m1x2 $2, b2;
        cvt.rn.f16x2.e2m1x2 $3, b3;
        }""",
        constraints="=r,=r,=r,=r,r", args=[raw], dtype=tl.uint32, is_pure=True, pack=4)


@triton.jit
def _nvfp4_eo(data_ptr, sf_ptr, base, valid, DIM: tl.constexpr, NT: tl.constexpr,
              CVT: tl.constexpr, SCALE: tl.constexpr, DT: tl.constexpr):
    """NVFP4 rows -> (even coordinates, odd coordinates), each [NT, DIM/2] in DT, block scale applied.
    Byte i holds coordinates 2i (low nibble) and 2i+1 (high nibble), so the low nibbles of a row ARE its even
    coordinates in order: no join / reshape. CVT 1: bit placement in fp32; 2: hardware e2m1x2 -> f16x2.
    SCALE 0: scales [NT, DIM/16] broadcast over a [NT, DIM/16, 8] view; 1: one (cached) scale load per element."""
    h = tl.arange(0, DIM // 2)
    raw = tl.load(data_ptr + base[:, None] * (DIM // 2) + h[None, :], mask=valid[:, None], other=0)
    if CVT == 2:
        w = _cvt_e2m1x2(raw)
        lo = (w & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True)
        hi = (w >> 16).to(tl.uint16).to(tl.float16, bitcast=True)
    else:
        lo = _e2m1(raw & 15, True)
        hi = _e2m1(raw >> 4, True)
    if SCALE == 0:
        g = tl.arange(0, DIM // 16)
        sf = tl.load(sf_ptr + base[:, None] * (DIM // 16) + g[None, :], mask=valid[:, None], other=0)
        sc = sf.to(tl.float8e4nv, bitcast=True).to(lo.dtype)[:, :, None]
        lo = tl.reshape(tl.reshape(lo, (NT, DIM // 16, 8)) * sc, (NT, DIM // 2))
        hi = tl.reshape(tl.reshape(hi, (NT, DIM // 16, 8)) * sc, (NT, DIM // 2))
    else:
        sf = tl.load(sf_ptr + base[:, None] * (DIM // 16) + (h // 8)[None, :], mask=valid[:, None], other=0)
        sc = sf.to(tl.float8e4nv, bitcast=True).to(lo.dtype)
        lo = lo * sc
        hi = hi * sc
    return lo.to(DT), hi.to(DT)


@triton.jit
def _decode_nvfp4_eo(
    q_ptr, k0, ksf, v0, vsf,
    req_to_token, req_indices, indices, seq_lens,
    part_o, part_ml, out_ptr,
    qk_scale, topk, tokens_per_split,
    q_stride_row, req_stride, idx_stride, out_stride_row,
    HEADS: tl.constexpr, GROUP: tl.constexpr, GROUP_PAD: tl.constexpr, DIM: tl.constexpr,
    SPLITS: tl.constexpr, BLOCK_N: tl.constexpr, HF: tl.constexpr, DIRECT: tl.constexpr,
    CVT: tl.constexpr, SCALE: tl.constexpr, PF: tl.constexpr,
):
    """NVFP4 K and V, computed on even / odd coordinate halves: s = q_even k_even^T + q_odd k_odd^T and
    o_even = p v_even, o_odd = p v_odd (two accumulators, written back interleaved). PF prefetches the next
    block's top-k positions and slots before this block's math, hiding the two dependent index loads."""
    DT: tl.constexpr = tl.float16 if CVT == 2 else DOT
    NT: tl.constexpr = BLOCK_N * HEADS if HF else BLOCK_N
    HD: tl.constexpr = DIM // 2
    row = tl.program_id(0)
    split = tl.program_id(2)
    qh, g_mask, tok, kvh, gh = _tile_layout(HF, HEADS, GROUP, GROUP_PAD, BLOCK_N)
    h = tl.arange(0, HD)
    qp = q_ptr + row * q_stride_row + qh[:, None] * DIM + 2 * h[None, :]
    q_e = tl.load(qp, mask=g_mask[:, None], other=0.0).to(DT)
    q_o = tl.load(qp + 1, mask=g_mask[:, None], other=0.0).to(DT)
    length = tl.load(seq_lens + row)
    req = tl.load(req_indices + row)
    m_i = tl.full((GROUP_PAD,), float("-inf"), tl.float32)
    l_i = tl.zeros((GROUP_PAD,), tl.float32)
    acc_e = tl.zeros((GROUP_PAD, HD), tl.float32)
    acc_o = tl.zeros((GROUP_PAD, HD), tl.float32)
    start = split * tokens_per_split
    end = start + tokens_per_split
    cols = start + tok
    pos = tl.load(indices + row * idx_stride + cols, mask=cols < topk, other=-1)
    valid = (cols < topk) & (pos >= 0) & (pos < length)
    slots = tl.load(req_to_token + req * req_stride + tl.where(valid, pos, 0), mask=valid, other=0)
    for off in range(start, end, BLOCK_N):
        if PF == 0:
            cols = off + tok
            pos = tl.load(indices + row * idx_stride + cols, mask=cols < topk, other=-1)
            valid = (cols < topk) & (pos >= 0) & (pos < length)
            slots = tl.load(req_to_token + req * req_stride + tl.where(valid, pos, 0), mask=valid, other=0)
        base = slots.to(tl.int64) * HEADS + kvh
        k_e, k_o = _nvfp4_eo(k0, ksf, base, valid, DIM, NT, CVT, SCALE, DT)
        v_e, v_o = _nvfp4_eo(v0, vsf, base, valid, DIM, NT, CVT, SCALE, DT)
        cur_valid = valid
        if PF:
            ncols = off + BLOCK_N + tok
            nin = (ncols < topk) & (ncols < end)
            npos = tl.load(indices + row * idx_stride + ncols, mask=nin, other=-1)
            valid = nin & (npos >= 0) & (npos < length)
            slots = tl.load(req_to_token + req * req_stride + tl.where(valid, npos, 0), mask=valid, other=0)
        s = tl.dot(q_e, tl.trans(k_e))
        s += tl.dot(q_o, tl.trans(k_o))
        s = s * qk_scale
        if HF:
            s = tl.where(cur_valid[None, :] & (gh[:, None] == kvh[None, :]), s, float("-inf"))
        else:
            s = tl.where(cur_valid[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp2(s - m_safe[:, None])
        alpha = tl.exp2(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(p, 1)
        pd = p.to(DT)
        acc_e = acc_e * alpha[:, None] + tl.dot(pd, v_e)
        acc_o = acc_o * alpha[:, None] + tl.dot(pd, v_o)
        m_i = m_new
    if DIRECT:
        inv = 1.0 / tl.maximum(l_i, 1e-30)
        o_ptr = out_ptr + row * out_stride_row + qh[:, None] * DIM + 2 * h[None, :]
        tl.store(o_ptr, (acc_e * inv[:, None]).to(out_ptr.dtype.element_ty), mask=g_mask[:, None])
        tl.store(o_ptr + 1, (acc_o * inv[:, None]).to(out_ptr.dtype.element_ty), mask=g_mask[:, None])
    else:
        base_o = (row * (HEADS * GROUP) + qh) * SPLITS + split
        po = part_o + base_o[:, None] * DIM + 2 * h[None, :]
        tl.store(po, acc_e, mask=g_mask[:, None])
        tl.store(po + 1, acc_o, mask=g_mask[:, None])
        tl.store(part_ml + base_o * 2, m_i, mask=g_mask)
        tl.store(part_ml + base_o * 2 + 1, l_i, mask=g_mask)


@triton.jit
def _merge_kernel(part_o, part_ml, out_ptr, v_global, out_stride_row,
                  QHEADS: tl.constexpr, DIM: tl.constexpr, SPLITS: tl.constexpr):
    row = tl.program_id(0)
    h = tl.program_id(1)
    sp = tl.arange(0, SPLITS)
    d = tl.arange(0, DIM)
    base = (row * QHEADS + h) * SPLITS + sp
    m = tl.load(part_ml + base * 2)
    l = tl.load(part_ml + base * 2 + 1)
    m_max = tl.max(m, 0)
    m_max = tl.where(m_max == float("-inf"), 0.0, m_max)
    w = tl.exp2(m - m_max)
    w = tl.where(m == float("-inf"), 0.0, w)
    denom = tl.sum(l * w, 0)
    o = tl.load(part_o + base[:, None] * DIM + d[None, :])
    o = tl.sum(o * w[:, None], 0) / tl.maximum(denom, 1e-30) * v_global
    tl.store(out_ptr + row * out_stride_row + h * DIM + d, o.to(out_ptr.dtype.element_ty))


# --- quantize kernels ---------------------------------------------------------------------------


@triton.jit
def _pack_store(dst_ptr, dst_base, idx, BM: tl.constexpr, DIM: tl.constexpr, WIDTH: tl.constexpr, rmask):
    PER: tl.constexpr = 8 // WIDTH
    v = tl.reshape(idx, (BM, DIM // PER, PER))
    shifts = tl.arange(0, PER) * WIDTH
    packed = tl.sum(v << shifts[None, None, :], 2).to(tl.uint8)
    c = tl.arange(0, DIM // PER)
    tl.store(dst_ptr + dst_base[:, None] * (DIM // PER) + c[None, :], packed, mask=rmask[:, None])


@triton.jit
def _tq_quantize_kernel(
    x_ptr, slots_ptr, R_ptr, R2_ptr, cb_ptr, bd_ptr, scratch_ptr,
    p0, p1, p2, scale_ptr, rnorm_ptr, qjl_ptr,
    n_rows,
    HEADS: tl.constexpr, DIM: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
    BITS: tl.constexpr, BITS_O: tl.constexpr, PROD: tl.constexpr, RENORM: tl.constexpr,
):
    r = tl.program_id(0) * BM + tl.arange(0, BM)
    rmask = r < n_rows
    tok = r // HEADS
    head = r % HEADS
    dst = tl.load(slots_ptr + tok, mask=rmask, other=0).to(tl.int64) * HEADS + head
    d = tl.arange(0, DIM)
    kk = tl.arange(0, BK)
    ss = tl.zeros((BM,), tl.float32)
    if BITS_O == 0:
        acc = tl.zeros((BM, DIM), tl.float32)
        for k0 in range(0, DIM, BK):
            xk = tl.load(x_ptr + r[:, None] * DIM + (k0 + kk)[None, :], mask=rmask[:, None], other=0.0)
            xf = xk.to(tl.float32)
            ss += tl.sum(xf * xf, 1)
            rk = tl.load(R_ptr + (k0 + kk)[:, None] * DIM + d[None, :]).to(DOT)
            acc += tl.dot(xk.to(DOT), rk)
        scale = tl.sqrt(ss / DIM)
        y = acc / tl.maximum(scale, 1e-30)[:, None]
        H: tl.constexpr = 1 << (BITS - 1)
        ay = tl.abs(y)
        idx = (y < 0).to(tl.int32) * H
        for t in tl.static_range(H - 1):
            idx += (ay > tl.load(bd_ptr + t)).to(tl.int32)
        yh = tl.load(cb_ptr + idx)
        if BITS == 4:
            _pack_store(p0, dst, idx, BM, DIM, 4, rmask)
        elif BITS == 3:
            _pack_store(p0, dst, idx & 3, BM, DIM, 2, rmask)
            _pack_store(p1, dst, idx >> 2, BM, DIM, 1, rmask)
        elif BITS == 2:
            _pack_store(p0, dst, idx, BM, DIM, 2, rmask)
        else:
            _pack_store(p0, dst, idx, BM, DIM, 1, rmask)
        if RENORM:
            yn = tl.sqrt(tl.sum(yh * yh, 1))
            scale = scale * (DIM ** 0.5) / tl.maximum(yn, 1e-30)
    else:  # 4 / 3 split on contiguous halves: codebook = [16 levels | 8 levels], bounds = [15 | 7]
        HD: tl.constexpr = DIM // 2
        dh = tl.arange(0, HD)
        acc_a = tl.zeros((BM, HD), tl.float32)
        acc_b = tl.zeros((BM, HD), tl.float32)
        for k0 in range(0, DIM, BK):
            xk = tl.load(x_ptr + r[:, None] * DIM + (k0 + kk)[None, :], mask=rmask[:, None], other=0.0)
            xf = xk.to(tl.float32)
            ss += tl.sum(xf * xf, 1)
            xd = xk.to(DOT)
            acc_a += tl.dot(xd, tl.load(R_ptr + (k0 + kk)[:, None] * DIM + dh[None, :]).to(DOT))
            acc_b += tl.dot(xd, tl.load(R_ptr + (k0 + kk)[:, None] * DIM + HD + dh[None, :]).to(DOT))
        scale = tl.sqrt(ss / DIM)
        inv = 1.0 / tl.maximum(scale, 1e-30)
        ya = acc_a * inv[:, None]
        yb = acc_b * inv[:, None]
        aya = tl.abs(ya)
        ie = (ya < 0).to(tl.int32) * 8
        for t in tl.static_range(7):
            ie += (aya > tl.load(bd_ptr + t)).to(tl.int32)
        ayb = tl.abs(yb)
        io = (yb < 0).to(tl.int32) * 4
        for t in tl.static_range(3):
            io += (ayb > tl.load(bd_ptr + 7 + t)).to(tl.int32)
        _pack_store(p0, dst, ie, BM, HD, 4, rmask)
        _pack_store(p1, dst, io & 3, BM, HD, 2, rmask)
        _pack_store(p2, dst, io >> 2, BM, HD, 1, rmask)
        if RENORM:
            ha = tl.load(cb_ptr + ie)
            hb = tl.load(cb_ptr + 20 + io)
            yn = tl.sqrt(tl.sum(ha * ha, 1) + tl.sum(hb * hb, 1))
            scale = scale * (DIM ** 0.5) / tl.maximum(yn, 1e-30)
    tl.store(scale_ptr + dst, scale.to(tl.float16), mask=rmask)
    if PROD:
        res = y - yh
        tl.store(rnorm_ptr + dst, tl.sqrt(tl.sum(res * res, 1)).to(tl.float16), mask=rmask)
        tl.store(scratch_ptr + r[:, None] * DIM + d[None, :], res, mask=rmask[:, None])
        tl.debug_barrier()
        acc2 = tl.zeros((BM, DIM), tl.float32)
        for k0 in range(0, DIM, BK):
            rs = tl.load(scratch_ptr + r[:, None] * DIM + (k0 + kk)[None, :], mask=rmask[:, None], other=0.0)
            r2 = tl.load(R2_ptr + (k0 + kk)[:, None] * DIM + d[None, :])
            acc2 += tl.dot(rs, r2)
        _pack_store(qjl_ptr, dst, (acc2 >= 0).to(tl.int32), BM, DIM, 1, rmask)


@triton.jit
def _nvfp4_quantize_kernel(x_ptr, slots_ptr, R_ptr, scratch_ptr, data_ptr, sf_ptr, n_rows,
                           HEADS: tl.constexpr, DIM: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
                           ROT: tl.constexpr):
    """NVFP4 (block 16, E4M3 block scale, global scale 1). With ROT the vector is first multiplied by
    the Hadamard rotation (through `scratch`, fp32), so the quantizer itself is the same code."""
    r = tl.program_id(0) * BM + tl.arange(0, BM)
    rmask = r < n_rows
    tok = r // HEADS
    head = r % HEADS
    dst = tl.load(slots_ptr + tok, mask=rmask, other=0).to(tl.int64) * HEADS + head
    G: tl.constexpr = DIM // 16
    g = tl.arange(0, G)
    p = tl.arange(0, 8)
    j = tl.arange(0, 2)
    off4 = g[None, :, None, None] * 16 + p[None, None, :, None] * 2 + j[None, None, None, :]
    m4 = rmask[:, None, None, None]
    if ROT:
        d = tl.arange(0, DIM)
        kk = tl.arange(0, BK)
        acc = tl.zeros((BM, DIM), tl.float32)
        for k0 in range(0, DIM, BK):
            xk = tl.load(x_ptr + r[:, None] * DIM + (k0 + kk)[None, :], mask=rmask[:, None], other=0.0)
            rk = tl.load(R_ptr + (k0 + kk)[:, None] * DIM + d[None, :]).to(DOT)
            acc += tl.dot(xk.to(DOT), rk)
        tl.store(scratch_ptr + r[:, None] * DIM + d[None, :], acc, mask=rmask[:, None])
        tl.debug_barrier()
        x4 = tl.load(scratch_ptr + r[:, None, None, None] * DIM + off4, mask=m4, other=0.0)
    else:
        x4 = tl.load(x_ptr + r[:, None, None, None] * DIM + off4, mask=m4, other=0.0).to(tl.float32)
    amax = tl.max(tl.max(tl.abs(x4), 3), 2)  # [BM, G]
    sf8 = (amax / 6.0).to(tl.float8e4nv)
    sf = sf8.to(tl.float32)
    scaled = x4 / tl.maximum(sf, 1e-30)[:, :, None, None]
    a = tl.abs(scaled)
    mag = ((a >= 0.25).to(tl.int32) + (a >= 0.75).to(tl.int32) + (a >= 1.25).to(tl.int32)
           + (a >= 1.75).to(tl.int32) + (a >= 2.5).to(tl.int32) + (a >= 3.5).to(tl.int32) + (a >= 5.0).to(tl.int32))
    nib = mag + (scaled < 0).to(tl.int32) * 8
    packed = tl.sum(nib << (j * 4)[None, None, None, :], 3).to(tl.uint8)  # [BM, G, 8]
    tl.store(data_ptr + dst[:, None, None] * (DIM // 2) + g[None, :, None] * 8 + p[None, None, :], packed,
             mask=rmask[:, None, None])
    tl.store(sf_ptr + dst[:, None] * G + g[None, :], sf8.to(tl.uint8, bitcast=True), mask=rmask[:, None])


# --- host side ------------------------------------------------------------------------------------


@dataclass
class Rot:
    R: torch.Tensor  # fp32 [D, D]
    R_bf16: torch.Tensor
    R2: torch.Tensor  # fp32, independent rotation for the QJL sketch


def make_rot(dim: int, device, seed: int = 0) -> Rot:
    R = T.rotation(dim, seed, device)
    return Rot(R, R.to(torch.bfloat16).contiguous(), T.rotation(dim, seed + 1, device))


@dataclass
class Pool:
    fmt: T.Fmt
    slots: int
    heads: int
    dim: int
    d0: torch.Tensor
    d1: torch.Tensor
    d2: torch.Tensor
    aux: torch.Tensor
    aux2: torch.Tensor
    qjl: torch.Tensor
    cb: torch.Tensor
    bounds: torch.Tensor

    def nbytes(self) -> int:
        seen = {t.data_ptr(): t for t in (self.d0, self.d1, self.d2, self.aux, self.aux2, self.qjl)}
        return sum(t.numel() * t.element_size() for t in seen.values())


def alloc_pool(fmt: T.Fmt, slots: int, heads: int, dim: int, device) -> Pool:
    u8 = dict(dtype=torch.uint8, device=device)
    dummy = torch.zeros(1, **u8)
    d0 = d1 = d2 = aux = aux2 = qjl = dummy
    cb = bounds = torch.zeros(1, dtype=torch.float32, device=device)
    if fmt.kind == "bf16":
        d0 = torch.empty(slots, heads, dim, dtype=torch.bfloat16, device=device)
    elif fmt.kind == "fp8":
        d0 = torch.empty(slots, heads, dim, dtype=torch.float8_e4m3fn, device=device)
    elif fmt.kind == "nvfp4":
        d0 = torch.empty(slots, heads, dim // 2, **u8)
        aux = torch.empty(slots, heads, dim // 16, **u8)
    else:
        cb, bounds = T.kernel_table(fmt.bits, device), T.code_table(fmt.bits, device)[1]
        if fmt.bits_odd:  # first half of the coordinates 4 bit | second half 3 bit (2-bit plane + 1-bit plane)
            cbo, bdo = T.kernel_table(fmt.bits_odd, device), T.code_table(fmt.bits_odd, device)[1]
            cb, bounds = torch.cat([cb, cbo]), torch.cat([bounds, bdo])
            d0 = torch.empty(slots, heads, dim // 4, **u8)
            d1 = torch.empty(slots, heads, dim // 8, **u8)
            d2 = torch.empty(slots, heads, dim // 16, **u8)
        else:
            first = {4: dim // 2, 3: dim // 4, 2: dim // 4, 1: dim // 8}[fmt.bits]
            d0 = torch.empty(slots, heads, first, **u8)
            if fmt.bits == 3:
                d1 = torch.empty(slots, heads, dim // 8, **u8)
        aux = torch.empty(slots, heads, dtype=torch.float16, device=device)
        if fmt.prod:
            aux2 = torch.empty(slots, heads, dtype=torch.float16, device=device)
            qjl = torch.empty(slots, heads, dim // 8, **u8)
    return Pool(fmt, slots, heads, dim, d0, d1, d2, aux, aux2, qjl, cb, bounds)


def quantize_into(pool: Pool, x: torch.Tensor, slots: torch.Tensor, rot: Rot, bm: int = 16) -> None:
    """Write x [T, heads, D] (bf16) into the pool at `slots` [T] (int32)."""
    f = pool.fmt
    x = x.contiguous()
    n_rows = x.shape[0] * pool.heads
    grid = (triton.cdiv(n_rows, bm),)
    if f.kind == "bf16":
        pool.d0[slots.long()] = x
    elif f.kind == "fp8":
        pool.d0[slots.long()] = x.float().clamp(-448, 448).to(torch.float8_e4m3fn)
    elif f.kind == "nvfp4":
        scratch = torch.empty(n_rows, pool.dim, dtype=torch.float32, device=x.device) if f.hadamard else pool.cb
        _nvfp4_quantize_kernel[grid](x, slots, rot.R_bf16, scratch, pool.d0, pool.aux, n_rows,
                                     HEADS=pool.heads, DIM=pool.dim, BM=bm, BK=32, ROT=f.hadamard, num_warps=4)
    else:
        scratch = torch.empty(n_rows, pool.dim, dtype=torch.float32, device=x.device) if f.prod else pool.cb
        _tq_quantize_kernel[grid](
            x, slots, rot.R_bf16, rot.R2, pool.cb, pool.bounds, scratch,
            pool.d0, pool.d1, pool.d2, pool.aux, pool.aux2, pool.qjl, n_rows,
            HEADS=pool.heads, DIM=pool.dim, BM=bm, BK=32, BITS=f.bits, BITS_O=f.bits_odd, PROD=f.prod, RENORM=f.renorm,
            num_warps=4,
        )


def rotate_queries(q: torch.Tensor, rot: Rot, prod: bool):
    """q [rows, QH, D] bf16 -> (q_rot bf16, q2 bf16 | None); fp32 intermediate so the QJL sketch sees q_rot unrounded."""
    qf = q.reshape(-1, q.shape[-1]).float() @ rot.R
    q2 = (qf @ rot.R2).to(torch.bfloat16).view_as(q) if prod else None
    return qf.to(torch.bfloat16).view_as(q), q2


def default_config(fmt_k: T.Fmt, fmt_v: T.Fmt, rows: int) -> dict:
    tq = "tq" in (fmt_k.kind, fmt_v.kind)  # the table-lookup formats need smaller tiles
    splits, block_n = (16, 32) if rows <= 32 else (8, 32)
    return dict(splits=splits, block_n=16 if tq else block_n, num_warps=4, num_stages=2, lut=0, unpack=1)


def sparse_decode(
    q: torch.Tensor,  # [rows, QH, D] bf16
    kpool: Pool, vpool: Pool, rot: Rot,
    req_to_token: torch.Tensor, req_indices: torch.Tensor, topk_indices: torch.Tensor, seq_lens: torch.Tensor,
    sm_scale: float,
    cfg: dict | None = None,
    unrotate: bool = True,
    partials_only: bool = False,  # time the main kernel alone (skips merge + un-rotation)
) -> torch.Tensor:
    rows, qh, dim = q.shape
    fk, fv = kpool.fmt, vpool.fmt
    cfg = cfg or default_config(fk, fv, rows)
    splits, block_n = cfg["splits"], cfg["block_n"]
    heads = kpool.heads
    group = qh // heads
    topk = topk_indices.shape[1]
    tokens_per_split = triton.cdiv(triton.cdiv(topk, splits), block_n) * block_n
    q = q.contiguous()
    q_in, q2 = (q, q)
    if fk.rotated:
        q_in, q2 = rotate_queries(q, rot, fk.prod)
        q_in = q_in.contiguous()
        q2 = q2.contiguous() if q2 is not None else q_in
    fmt_id = {"bf16": F_BF16, "fp8": F_FP8, "nvfp4": F_NVFP4, "tq": F_TQ}
    hf = int(cfg.get("hf", 0))
    direct = splits == 1 and cfg.get("direct", True)  # one split: the kernel writes the normalized output
    part_o = torch.empty((rows, qh, splits, dim) if not direct else (1,), dtype=torch.float32, device=q.device)
    part_ml = torch.empty((rows, qh, splits, 2) if not direct else (1,), dtype=torch.float32, device=q.device)
    v_rot = fv.rotated
    out = torch.empty((rows, qh, dim), dtype=torch.float32 if v_rot else q.dtype, device=q.device)
    grid = (rows, 1 if hf else heads, splits)
    group_pad = max(16, triton.next_power_of_2(qh if hf else group))
    common = dict(HEADS=heads, GROUP=group, GROUP_PAD=group_pad, DIM=dim, SPLITS=splits, BLOCK_N=block_n,
                  LUT=cfg["lut"], UNPACK=cfg["unpack"], HF=hf, DIRECT=direct,
                  num_warps=cfg["num_warps"], num_stages=cfg["num_stages"])
    if cfg.get("engine") == "cutile":
        import cutile_decode

        direct = cutile_decode.launch(q_in, kpool, vpool, req_to_token, req_indices, topk_indices, seq_lens, part_o,
                                      part_ml, out, sm_scale * LOG2E, topk, tokens_per_split, heads, group, dim,
                                      splits, block_n, cfg)
    elif cfg.get("eo") and fk.kind == fv.kind == "nvfp4":
        _decode_nvfp4_eo[grid](
            q_in, kpool.d0, kpool.aux, vpool.d0, vpool.aux,
            req_to_token, req_indices, topk_indices, seq_lens,
            part_o, part_ml, out,
            sm_scale * LOG2E, topk, tokens_per_split,
            q_in.stride(0), req_to_token.stride(0), topk_indices.stride(0), out.stride(0),
            HEADS=heads, GROUP=group, GROUP_PAD=group_pad, DIM=dim, SPLITS=splits, BLOCK_N=block_n, HF=hf,
            DIRECT=direct, CVT=cfg.get("cvt", 1), SCALE=cfg.get("scale", 0), PF=cfg.get("pf", 0),
            num_warps=cfg["num_warps"], num_stages=cfg["num_stages"],
        )
    elif fk.bits_odd or fv.bits_odd:
        assert fk.bits_odd and fv.bits_odd and not fk.prod, "the 3.5-bit kernel serves K and V together"
        _decode_kernel_h[grid](
            q_in, kpool.d0, kpool.d1, kpool.d2, kpool.aux, kpool.cb,
            vpool.d0, vpool.d1, vpool.d2, vpool.aux, vpool.cb,
            req_to_token, req_indices, topk_indices, seq_lens,
            part_o, part_ml, out,
            sm_scale * LOG2E, topk, tokens_per_split,
            q_in.stride(0), req_to_token.stride(0), topk_indices.stride(0), out.stride(0),
            **common,
        )
    else:
        _decode_kernel[grid](
            q_in, q2,
            kpool.d0, kpool.d1, kpool.aux, kpool.aux2, kpool.qjl, kpool.cb,
            vpool.d0, vpool.d1, vpool.aux, vpool.cb,
            req_to_token, req_indices, topk_indices, seq_lens,
            part_o, part_ml, out,
            sm_scale * LOG2E, topk, tokens_per_split,
            q_in.stride(0), req_to_token.stride(0), topk_indices.stride(0), out.stride(0),
            K_FMT=fmt_id[fk.kind], K_BITS=fk.bits, K_PROD=fk.prod,
            V_FMT=fmt_id[fv.kind], V_BITS=fv.bits,
            **common,
        )
    if partials_only:
        return out if direct else part_o
    if not direct:
        _merge_kernel[(rows, qh)](part_o, part_ml, out, 1.0, out.stride(0),
                                  QHEADS=qh, DIM=dim, SPLITS=splits, num_warps=4)
    if v_rot:
        if unrotate:
            out = out.reshape(-1, dim) @ rot.R.T
        return out.to(q.dtype).view(rows, qh, dim)
    return out
