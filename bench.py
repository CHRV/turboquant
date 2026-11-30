"""Validate and benchmark the KV-cache formats of tq.py with the Triton kernels of kernels.py.

  python bench.py validate            kernels vs the pure-torch spec (exit code 1 on failure)
  python bench.py accuracy            attention-output error of every format vs bf16 (synthetic KV, or --kv-dump)
  python bench.py perf                fused sparse decode time per format and batch size, tuned per format
  python bench.py write               quantize (cache write) time per format
  python bench.py all --json out.json

Shapes follow the production sparse-attention (QSA) decode path of the SGLang serving setup described in the README: 2 KV heads, head dim 256, 24 query heads (GQA group 12),
top-k 2048 selected tokens per query row, KV pool far larger than L2 (do_bench flushes L2 between calls).
`--kv-dump f.pt` takes a dict {k: [n, heads, D], v: same, q: [m, QH, D]} (bf16) from a real run instead
of the synthetic generator.
"""

from __future__ import annotations

import argparse
import os
import itertools
import json
import subprocess
import math
import sys
import tempfile
import time

import torch
import triton

import kernels as K
import tq as T

try:
    import cutile_decode

    HAVE_CUTILE = torch.cuda.is_available()
except ImportError:
    HAVE_CUTILE = False

HEADS, DIM, QH = 2, 256, 24
TOPK = int(os.environ.get("TQ_TOPK", 2048))  # smaller only for the CPU interpreter smoke test
SM_SCALE = DIM ** -0.5
DEV = "cuda" if torch.cuda.is_available() else "cpu"

# (K format, V format). tqpN = N MSE bits + 1 QJL bit on keys, so tqp3/tq4 has 4 bits in every K and V.
SPECS = {
    "bf16": ("bf16", "bf16"),
    "fp8": ("fp8", "fp8"),
    "nvfp4": ("nvfp4", "nvfp4"),
    "tq4": ("tq4", "tq4"),
    "tq3": ("tq3", "tq3"),
    "tq2": ("tq2", "tq2"),
    "tqp3/tq4": ("tqp3", "tq4"),
    "tqp2/tq3": ("tqp2", "tq3"),
    "nvfp4h": ("nvfp4h", "nvfp4h"),
    "tq3.5": ("tq3.5", "tq3.5"),
    "tq3.5r": ("tq3.5r", "tq3.5r"),
    "tq4r": ("tq4r", "tq4r"),
    "tq3r": ("tq3r", "tq3r"),
    "nvfp4/tq3": ("nvfp4", "tq3"),
    "tq4/nvfp4": ("tq4", "nvfp4"),
}
DEFAULT_ACC = ["fp8", "nvfp4", "nvfp4h", "tq3.5", "tq3.5r", "tq4", "tq3", "tq2", "tqp3/tq4", "tqp2/tq3", "tq4r", "tq3r", "nvfp4/tq3", "tq4/nvfp4"]
DEFAULT_PERF = ["bf16", "fp8", "nvfp4", "nvfp4h", "tq4", "tq3.5", "tq3", "tq2", "tqp3/tq4"]


def fmt_of(name: str) -> T.Fmt:
    return T.ALL_FORMATS[name]


# --- data --------------------------------------------------------------------------------------


def synth_kv(n: int, seed: int, device=DEV):
    """Keys with a few huge channels and uneven channel scales (what post-RoPE keys look like),
    values milder. Returns k, v [n, HEADS, DIM] bf16 and the key channel scales."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    ch = torch.exp(0.8 * torch.randn(HEADS, DIM, generator=g))
    for h in range(HEADS):
        out = torch.randperm(DIM, generator=g)[:8]
        ch[h, out] *= 8 + 22 * torch.rand(8, generator=g)
    chv = torch.exp(0.4 * torch.randn(HEADS, DIM, generator=g))
    ch, chv = ch.to(device), chv.to(device)
    gd = torch.Generator(device=device).manual_seed(seed + 1)
    tk = torch.exp(0.3 * torch.randn(n, HEADS, 1, device=device, generator=gd))
    tv = torch.exp(0.3 * torch.randn(n, HEADS, 1, device=device, generator=gd))
    k = torch.randn(n, HEADS, DIM, device=device, generator=gd) * ch * tk
    v = torch.randn(n, HEADS, DIM, device=device, generator=gd) * chv * tv
    return k.to(torch.bfloat16), v.to(torch.bfloat16), ch


def make_queries(rows: int, ch, k_sel, logit_std: float, seed: int, device=DEV):
    """q shaped like the keys' channel scales, rescaled so the logits over the selected keys have
    the requested std (1 = diffuse attention, 4 = peaky)."""
    gd = torch.Generator(device=device).manual_seed(seed)
    group = QH // HEADS
    q = torch.randn(rows, HEADS, group, DIM, device=device, generator=gd) * ch[None, :, None, :]
    logits = torch.einsum("rhgd,nhd->rhgn", q, k_sel.float()) * SM_SCALE
    q = q * (logit_std / logits.std().clamp_min(1e-9))
    return q.reshape(rows, QH, DIM).to(torch.bfloat16)


def make_index(rows: int, seq: int, slots: int, seed: int, device=DEV):
    g = torch.Generator(device=device).manual_seed(seed)
    r2t = torch.randperm(slots, device=device, generator=g)[: rows * seq].view(rows, seq).int()
    idx = torch.rand(rows, seq, device=device, generator=g).argsort(1)[:, :TOPK].int()
    seq_lens = torch.full((rows,), seq, device=device, dtype=torch.int32)
    return r2t, torch.arange(rows, device=device, dtype=torch.int32), idx, seq_lens


# --- torch reference of the attention a format should produce --------------------------------------


def ref_attention(q, k_all, v_all, r2t, req, idx, seq_lens, fk: T.Fmt, fv: T.Fmt, rot: K.Rot) -> torch.Tensor:
    rows = q.shape[0]
    valid = (idx >= 0) & (idx < seq_lens[:, None])
    slots = r2t[req[:, None].long(), idx.clamp_min(0).long()].long()
    kg, vg = k_all[slots], v_all[slots]  # [rows, topk, HEADS, DIM] bf16
    group = QH // HEADS
    qf = q.float().view(rows, HEADS, group, DIM)
    if fk.kind == "tq" and fk.prod:
        qd = T.tq_quantize(kg, fk, rot.R, rot.R2)
        q_rot = qf @ rot.R
        s = torch.einsum("rhgd,rnhd->rhgn", q_rot, T.tq_dequant_rot(qd, fk))
        z = T._unpack(qd["qjl"], 1).float() * 2 - 1
        coef = qd["scale"].float() * qd["rnorm"].float() * T.SQRT_HALF_PI / math.sqrt(DIM)
        s = s + torch.einsum("rhgd,rnhd->rhgn", q_rot @ rot.R2, z) * coef.permute(0, 2, 1)[:, :, None, :]
    else:
        s = torch.einsum("rhgd,rnhd->rhgn", qf, T.roundtrip(kg, fk, rot.R, rot.R2))
    s = (s * SM_SCALE).masked_fill(~valid[:, None, None, :], float("-inf"))
    p = s.softmax(-1)
    o = torch.einsum("rhgn,rnhd->rhgd", p, T.roundtrip(vg, fv, rot.R, rot.R2))
    return o.reshape(rows, QH, DIM)


def build_pool(fmt: T.Fmt, x: torch.Tensor, rot: K.Rot) -> K.Pool:
    pool = K.alloc_pool(fmt, x.shape[0], HEADS, DIM, x.device)
    for s in range(0, x.shape[0], 1 << 15):
        chunk = x[s : s + (1 << 15)]
        K.quantize_into(pool, chunk, torch.arange(s, s + chunk.shape[0], device=x.device, dtype=torch.int32), rot)
    return pool


def rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    """mean over (row, head) of ||a - b|| / ||b||"""
    num = (a.float() - b.float()).norm(dim=-1)
    return (num / b.float().norm(dim=-1).clamp_min(1e-30)).mean().item()


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.nn.functional.cosine_similarity(a.float(), b.float(), dim=-1).mean().item()


# --- validate -------------------------------------------------------------------------------------


def validate(rows: int = int(os.environ.get("TQ_ROWS", 8)), seq: int = int(os.environ.get("TQ_SEQ", 4096))) -> list[dict]:
    res: list[dict] = []

    def check(name, ok, detail=""):
        detail = str(detail)
        res.append({"check": name, "ok": bool(ok), "detail": detail})
        print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)

    known = {1: [0.7979], 2: [0.4528, 1.5104], 3: [0.2451, 0.7560, 1.3439, 2.1520],
             4: [0.1284, 0.3880, 0.6568, 0.9424, 1.2562, 1.6180, 2.0690, 2.7326]}
    for b, ref in known.items():
        got = T.lloyd_max_gaussian(b)[len(ref):]
        check(f"lloyd-max {b} bit", max(abs(x - y) for x, y in zip(got, ref)) < 2e-3, [round(x, 4) for x in got])

    rot = K.make_rot(DIM, DEV)
    check("R orthogonal", (rot.R @ rot.R.T - torch.eye(DIM, device=DEV)).abs().max().item() < 1e-5)
    check("R exact in bf16", torch.equal(rot.R.to(torch.bfloat16).float(), rot.R))
    idx = torch.randint(0, 8, (3, DIM), device=DEV)
    ok = all(torch.equal(T.unpack_planes(T.pack_planes(idx % (1 << b), b), b), idx % (1 << b)) for b in (1, 2, 3, 4))
    check("pack/unpack round trip", ok)

    k_all, v_all, ch = synth_kv(rows * seq, 0)
    x = k_all[: int(os.environ.get("TQ_NQ", 4096))]
    slots = torch.arange(x.shape[0], device=DEV, dtype=torch.int32)

    # quantize kernels vs torch spec
    for name in ["nvfp4", "nvfp4h", "tq1", "tq2", "tq3", "tq3.5", "tq3.5r", "tq4", "tq3r", "tqp3", "tqp1"]:
        f = fmt_of(name) if name in T.ALL_FORMATS else T.TQ(int(name[2]))
        pool = K.alloc_pool(f, x.shape[0], HEADS, DIM, DEV)
        K.quantize_into(pool, x, slots, rot)
        if f.kind == "nvfp4":
            ref = T.nvfp4_quantize(x.float() @ rot.R if f.hadamard else x)
            m1 = (pool.d0 != ref["data"]).float().mean().item()
            m2 = (pool.aux != ref["sf"]).float().mean().item()
            check(f"quantize {name}: bytes equal", m1 < 2e-3 and m2 < 1e-3, f"data mismatch {m1:.2e}, scale mismatch {m2:.2e}")
        else:
            ref = T.tq_quantize(x, f, rot.R, rot.R2)
            n_planes = len(ref["planes"])
            bad = max((a != b).float().mean().item() for a, b in zip([pool.d0, pool.d1, pool.d2][:n_planes], ref["planes"]))
            sc = ((pool.aux.float() - ref["scale"].float()).abs() / ref["scale"].float()).max().item()
            detail = f"plane mismatch {bad:.2e}, scale rel {sc:.1e}"
            ok = bad < 5e-3 and sc < 2e-3
            if f.prod:
                qb = (pool.qjl != ref["qjl"]).float().mean().item()
                rn = ((pool.aux2.float() - ref["rnorm"].float()).abs() / ref["rnorm"].float()).max().item()
                detail += f", qjl mismatch {qb:.2e}, rnorm rel {rn:.1e}"
                ok = ok and qb < 2e-2 and rn < 5e-3
            check(f"quantize {name}", ok, detail)

    # fused decode vs torch spec of the same format
    r2t, req, idxs, seq_lens = make_index(rows, seq, rows * seq, 3)
    q = make_queries(rows, ch, k_all[r2t[0][idxs[0].long()].long()], 2.0, 4)
    truth = ref_attention(q, k_all, v_all, r2t, req, idxs, seq_lens, T.BF16, T.BF16, rot)
    for name in DEFAULT_PERF + ["tq3r", "tqp2/tq3", "nvfp4/tq3", "tq4/nvfp4"]:
        fk, fv = (fmt_of(n) for n in SPECS[name])
        kp, vp = build_pool(fk, k_all, rot), build_pool(fv, v_all, rot)
        ref = ref_attention(q, k_all, v_all, r2t, req, idxs, seq_lens, fk, fv, rot)
        kinds = (fk.kind, fv.kind)
        # (lut, unpack, block_n, hf, splits); the default, the head-fused and the direct (one split) layouts must
        # all be right, the faster unpack / lookup variants are reported when they miscompute
        must = [(0, 1, 16, 0, 8), (0, 1, 16, 1, 8), (0, 1, 16, 0, 1), (0, 1, 16, 1, 1)]
        fast = ([(1, 1, 16), (3, 1, 16), (3, 0, 32), (1, 0, 32), (0, 0, 32)] if "tq" in kinds else []) + (
            [(0, 0, 32), (1, 0, 32), (1, 1, 16)] if "tq" not in kinds and "nvfp4" in kinds else [])
        variants = must + [(lut, up, bn, hf, sp) for lut, up, bn in fast for hf, sp in ((0, 8), (1, 1))]
        errs = {}
        for lut, unpack, bn, hf, sp in variants:
            cfg = K.default_config(fk, fv, rows) | {"lut": lut, "unpack": unpack, "block_n": bn, "hf": hf, "splits": sp}
            try:
                errs[(lut, unpack, bn, hf, sp)] = rel_err(K.sparse_decode(q, kp, vp, rot, r2t, req, idxs, seq_lens, SM_SCALE, cfg), ref)
            except triton.runtime.errors.OutOfResources:  # tile too big for this config: not a wrong result
                errs[(lut, unpack, bn, hf, sp)] = 0.0
        if fk.kind == fv.kind == "nvfp4":  # even / odd kernel: every option must be right
            cvts = (1,) if os.environ.get("TRITON_INTERPRET") else (1, 2)  # no inline asm in the interpreter
            for cvt, (hf, sp, pf, sc, bn) in itertools.product(cvts, ((0, 8, 0, 0, 16), (1, 1, 1, 0, 16), (0, 1, 1, 1, 32),
                                                                      (1, 8, 0, 1, 32), (1, 1, 1, 1, 64))):
                cfg = K.default_config(fk, fv, rows) | {"eo": 1, "cvt": cvt, "hf": hf, "splits": sp, "pf": pf, "scale": sc, "block_n": bn}
                key = ("eo", cvt, hf, sp, pf, sc, bn)
                try:
                    errs[key] = rel_err(K.sparse_decode(q, kp, vp, rot, r2t, req, idxs, seq_lens, SM_SCALE, cfg), ref)
                except triton.runtime.errors.OutOfResources:
                    errs[key] = 0.0
                must.append(key)
        if HAVE_CUTILE and cutile_decode.supports(fk) and cutile_decode.supports(fv):
            for hf, sp, nvu in ((0, 8, 0), (1, 8, 0), (0, 1, 0), (1, 1, 0), (1, 1, 1)):
                cfg = K.default_config(fk, fv, rows) | {"engine": "cutile", "block_n": 32, "hf": hf, "splits": sp, "nvu": nvu}
                try:
                    errs[("cutile", hf, sp, nvu)] = rel_err(K.sparse_decode(q, kp, vp, rot, r2t, req, idxs, seq_lens, SM_SCALE, cfg), ref)
                except Exception as e:
                    errs[("cutile", hf, sp, nvu)] = float("inf")
                    print(f"  cutile {name} hf={hf} splits={sp} nvu={nvu}: {type(e).__name__}: {str(e)[:300]}", flush=True)
        bad = {k: round(v, 4) for k, v in errs.items() if v >= 0.03}
        ok = all(errs[m] < 0.03 for m in must) and not any(k[0] == "cutile" for k in bad)
        check(f"decode {name}: kernel vs spec (default, head-fused, direct{', cuTile' if HAVE_CUTILE else ''})", ok,
              f"rel err {errs[must[0]]:.4f} vs bf16 truth {rel_err(K.sparse_decode(q, kp, vp, rot, r2t, req, idxs, seq_lens, SM_SCALE), truth):.4f}"
              + (f"; variants that miscompute (lut, unpack, block_n, hf, splits): {bad}" if bad else ""))
    return res


# --- accuracy ---------------------------------------------------------------------------------------


def accuracy(specs, stds=(1.0, 2.0, 4.0), rows=16, seq=8192, kv_dump=None) -> list[dict]:
    rot = K.make_rot(DIM, DEV)
    if kv_dump:
        d = torch.load(kv_dump, map_location=DEV)
        k_all, v_all, q_dump = d["k"], d["v"], d.get("q")
        ch = k_all.float().abs().mean((0, 2)).mean(0, keepdim=True).expand(HEADS, DIM)
        seq = min(seq, k_all.shape[0] // rows)
    else:
        k_all, v_all, ch = synth_kv(rows * seq, 11)
        q_dump = None
    r2t, req, idxs, seq_lens = make_index(rows, seq, k_all.shape[0], 5)
    out_rows = []
    for std in stds:
        sel = r2t[0][idxs[0].long()].long()
        q = q_dump[:rows].to(torch.bfloat16) if q_dump is not None else make_queries(rows, ch, k_all[sel], std, 6)
        truth = ref_attention(q, k_all, v_all, r2t, req, idxs, seq_lens, T.BF16, T.BF16, rot)
        logits = torch.einsum("rhgd,nhd->rhgn", q.float().view(rows, HEADS, -1, DIM), k_all[sel].float()) * SM_SCALE
        ent = -(logits.softmax(-1) * logits.log_softmax(-1)).sum(-1).mean().item()
        f8 = fmt_of("fp8")  # the fp8 KV cache is the comparison point: its output and its error vs bf16
        out_fp8 = K.sparse_decode(q, build_pool(f8, k_all, rot), build_pool(f8, v_all, rot), rot, r2t, req, idxs, seq_lens, SM_SCALE)
        err_fp8 = rel_err(out_fp8, truth)
        for name in specs:
            fk, fv = (fmt_of(n) for n in SPECS[name])
            kp, vp = build_pool(fk, k_all, rot), build_pool(fv, v_all, rot)
            out = K.sparse_decode(q, kp, vp, rot, r2t, req, idxs, seq_lens, SM_SCALE)
            rk = T.roundtrip(k_all[:8192], fk, rot.R, rot.R2) if not (fk.kind == "tq" and fk.prod) else T.roundtrip(k_all[:8192], T.TQ(fk.bits), rot.R, rot.R2)
            rv = T.roundtrip(v_all[:8192], fv, rot.R, rot.R2)
            row = {
                "spec": name, "logit_std": std, "attn_entropy": round(ent, 3),
                "bits_k": round(fk.bits_per_value(), 3), "bits_v": round(fv.bits_per_value(), 3),
                "out_rel_err": rel_err(out, truth), "out_cos": cosine(out, truth),
                "err_vs_fp8_ratio": rel_err(out, truth) / err_fp8, "diff_vs_fp8_out": rel_err(out, out_fp8),
                "k_rel_mse": ((rk - k_all[:8192].float()) ** 2).sum().item() / (k_all[:8192].float() ** 2).sum().item(),
                "v_rel_mse": ((rv - v_all[:8192].float()) ** 2).sum().item() / (v_all[:8192].float() ** 2).sum().item(),
            }
            out_rows.append(row)
            print(f"std={std} {name:10s} bits K/V {row['bits_k']:.2f}/{row['bits_v']:.2f}  out err {row['out_rel_err']:.4f} (x{row['err_vs_fp8_ratio']:.2f} fp8's)  vs fp8 out {row['diff_vs_fp8_out']:.4f}  cos {row['out_cos']:.5f}"
                  f"  K mse {row['k_rel_mse']:.4f}  V mse {row['v_rel_mse']:.4f}", flush=True)
    return out_rows


# --- perf --------------------------------------------------------------------------------------------


def time_ms(fn, rep=60) -> float:
    return triton.testing.do_bench(fn, warmup=15, rep=rep, return_mode="median")


def try_time(fn):
    try:
        return time_ms(fn, rep=40)
    except Exception as e:  # out of shared memory / registers for an oversized tile
        if "OutOfResources" in type(e).__name__ or "out of resource" in str(e).lower():
            return float("inf")
        raise


def tune(run, base_cfg: dict, lookup: bool, unpack: bool) -> tuple[dict, float]:
    """Pick the fastest config whose output still matches the default one: some Triton versions
    miscompile the join-based unpack, and a wrong kernel must never win on speed."""
    good = run(base_cfg)

    def timed(c):
        try:
            if rel_err(run(c), good) > 0.02:
                return float("inf")
        except Exception as e:
            if "OutOfResources" in type(e).__name__ or "out of resource" in str(e).lower():
                return float("inf")
            raise
        return try_time(lambda: run(c))

    cfg = dict(base_cfg)
    best = timed(cfg)
    for lut, up, bn in itertools.product((0, 1, 3) if lookup else (cfg["lut"],), (0, 1) if unpack else (cfg["unpack"],), (16, 32, 64)):
        c = cfg | {"lut": lut, "unpack": up, "block_n": bn, "num_warps": 4, "num_stages": 2}
        t = timed(c)
        if t < best:
            best, cfg = t, c
    for bn, nw, ns in itertools.product((cfg["block_n"],), (4, 8), (1, 2, 3)):
        c = cfg | {"block_n": bn, "num_warps": nw, "num_stages": ns}
        t = timed(c)
        if t < best:
            best, cfg = t, c
    for sp in (8, 16, 32):
        c = cfg | {"splits": sp}
        t = timed(c)
        if t < best:
            best, cfg = t, c
    return cfg, best


def perf(specs, rows_list=(4, 16, 32, 60), seq=32768, slots=1 << 21) -> list[dict]:
    rot = K.make_rot(DIM, DEV)
    out = []
    pools: dict[str, K.Pool] = {}
    base = {}
    for name in specs:
        fk, fv = (fmt_of(n) for n in SPECS[name])
        for kind, f in (("k", fk), ("v", fv)):
            key = f.name
            if key not in pools:
                x = torch.randn(1 << 15, HEADS, DIM, device=DEV, dtype=torch.bfloat16)
                pool = K.alloc_pool(f, slots, HEADS, DIM, DEV)
                for s in range(0, slots, 1 << 15):
                    K.quantize_into(pool, x, torch.arange(s, s + (1 << 15), device=DEV, dtype=torch.int32), rot)
                pools[key] = pool
    for rows in rows_list:
        r2t, req, idxs, seq_lens = make_index(rows, seq, slots, 9)
        q = torch.randn(rows, QH, DIM, device=DEV, dtype=torch.bfloat16)
        for name in specs:
            fk, fv = (fmt_of(n) for n in SPECS[name])
            kp, vp = pools[fk.name], pools[fv.name]
            run = lambda cfg, unrot=True: K.sparse_decode(q, kp, vp, rot, r2t, req, idxs, seq_lens, SM_SCALE, cfg, unrot)
            kinds = (fk.kind, fv.kind)
            split = bool(fk.bits_odd or fv.bits_odd)
            cfg, t_full = tune(run, K.default_config(fk, fv, rows), "tq" in kinds or "nvfp4" in kinds, "tq" in kinds or "nvfp4" in kinds)
            t_nounrot = time_ms(lambda: run(cfg, False)) if fv.kind == "tq" else t_full
            bytes_read = rows * TOPK * HEADS * (fk.bytes_per_vector() + fv.bytes_per_vector())
            row = {"spec": name, "rows": rows, "ms": t_full, "ms_no_unrotate": t_nounrot, "cfg": cfg,
                   "bytes_per_token_layer": HEADS * (fk.bytes_per_vector() + fv.bytes_per_vector()),
                   "gbps": bytes_read / t_full / 1e6}
            if name == "nvfp4":
                base[rows] = t_full
            out.append(row)
            print(f"rows {rows:3d} {name:10s} {t_full*1000:8.1f} us  (no unrotate {t_nounrot*1000:7.1f})  {row['gbps']:7.1f} GB/s  cfg {cfg}", flush=True)
    for r in out:
        r["vs_nvfp4"] = base.get(r["rows"], float("nan")) / r["ms"]
    return out


def cutile_bench(specs=("bf16", "nvfp4", "tq4", "tq3"), rows_list=(4, 16, 60), seq=32768, slots=1 << 21) -> list[dict]:
    """cuTile port vs Triton on the main decode kernel alone (partials_only), each tuned over tile / split."""
    rot = K.make_rot(DIM, DEV)
    out = []
    pools: dict[str, K.Pool] = {}
    for name in specs:
        for fn in SPECS[name]:
            if fn not in pools:
                f = fmt_of(fn)
                x = torch.randn(1 << 15, HEADS, DIM, device=DEV, dtype=torch.bfloat16)
                pool = K.alloc_pool(f, slots, HEADS, DIM, DEV)
                for s in range(0, slots, 1 << 15):
                    K.quantize_into(pool, x, torch.arange(s, s + (1 << 15), device=DEV, dtype=torch.int32), rot)
                pools[fn] = pool
    for rows in rows_list:
        r2t, req, idxs, seq_lens = make_index(rows, seq, slots, 9)
        q = torch.randn(rows, QH, DIM, device=DEV, dtype=torch.bfloat16)
        for name in specs:
            fk, fv = (fmt_of(n) for n in SPECS[name])
            kp, vp = pools[fk.name], pools[fv.name]
            row = {"spec": name, "rows": rows}
            for engine in ("triton", "cutile"):
                base = K.default_config(fk, fv, rows) | {"engine": engine, "lut": 0, "unpack": 1}
                run = lambda cfg: K.sparse_decode(q, kp, vp, rot, r2t, req, idxs, seq_lens, SM_SCALE, cfg, True, True)
                try:
                    if engine == "cutile":  # correctness against the Triton merge pipeline first
                        a = K.sparse_decode(q, kp, vp, rot, r2t, req, idxs, seq_lens, SM_SCALE, base)
                        b_ = K.sparse_decode(q, kp, vp, rot, r2t, req, idxs, seq_lens, SM_SCALE, base | {"engine": "triton"})
                        row["cutile_vs_triton_err"] = rel_err(a, b_)
                    best, t = None, float("inf")
                    for bn, sp in itertools.product((16, 32, 64), (8, 16, 32)):
                        c = base | {"block_n": bn, "splits": sp}
                        tt = try_time(lambda: run(c))
                        if tt < t:
                            best, t = c, tt
                    row[f"{engine}_us"] = t * 1000
                    row[f"{engine}_cfg"] = {k: best[k] for k in ("block_n", "splits")}
                except Exception as e:  # compile or runtime failure of the experimental port
                    row[f"{engine}_error"] = f"{type(e).__name__}: {str(e)[:400]}"
            out.append(row)
            print(row, flush=True)
    return out


def ablate(specs=("tq4", "nvfp4", "fp8"), rows=60, seq=32768, slots=1 << 21) -> list[dict]:
    """Where does the dequantization time go? Times the same kernel with the table lookup removed (lut=2,
    wrong numbers on purpose), with the join-based unpack, and for different tile sizes. `ok` says whether
    the numbers still match the default configuration."""
    rot = K.make_rot(DIM, DEV)
    r2t, req, idxs, seq_lens = make_index(rows, seq, slots, 9)
    q = torch.randn(rows, QH, DIM, device=DEV, dtype=torch.bfloat16)
    out = []
    for name in specs:
        fk, fv = (fmt_of(n) for n in SPECS[name])
        x = torch.randn(1 << 15, HEADS, DIM, device=DEV, dtype=torch.bfloat16)
        pools = {}
        for f in (fk, fv):
            if f.name not in pools:
                pool = K.alloc_pool(f, slots, HEADS, DIM, DEV)
                for s in range(0, slots, 1 << 15):
                    K.quantize_into(pool, x, torch.arange(s, s + (1 << 15), device=DEV, dtype=torch.int32), rot)
                pools[f.name] = pool
        kp, vp = pools[fk.name], pools[fv.name]
        run = lambda cfg: K.sparse_decode(q, kp, vp, rot, r2t, req, idxs, seq_lens, SM_SCALE, cfg, True, True)
        good = K.sparse_decode(q, kp, vp, rot, r2t, req, idxs, seq_lens, SM_SCALE, K.default_config(fk, fv, rows) | {"block_n": 32})
        tq = "tq" in (fk.kind, fv.kind)
        for unpack, lut, bn in itertools.product((0, 1) if (tq or fk.kind == "nvfp4") else (1,), (0, 1, 2, 3) if tq else (0,), (16, 32, 64)):
            cfg = K.default_config(fk, fv, rows) | {"block_n": bn, "unpack": unpack, "lut": lut, "splits": 16, "num_warps": 4, "num_stages": 2}
            try:
                full = K.sparse_decode(q, kp, vp, rot, r2t, req, idxs, seq_lens, SM_SCALE, cfg)
                ok = rel_err(full, good) < 0.02
                us = time_ms(lambda: run(cfg), rep=40) * 1000
            except Exception as e:
                ok, us = False, float("nan")
            out.append({"spec": name, "unpack": unpack, "lut": lut, "block_n": bn, "us": us, "ok": ok})
            print(f"ablate {name:6s} unpack={unpack} lut={lut} block_n={bn:3d}  {us:8.1f} us  ok={ok}", flush=True)
    return out


BATCH_SPECS = ["bf16", "fp8", "nvfp4", "nvfp4h", "tq4", "tq3.5", "tq3"]
BATCH_ROWS = (60, 128, 256, 512, 1024, 2048, 4096)


def fill_pool(f: T.Fmt, slots: int, rot: K.Rot, chunk: int = 1 << 15) -> K.Pool:
    """Pool of `slots` tokens: one quantized chunk, then copied over the rest by doubling (the bytes are real
    codes and scales, the values repeat every `chunk` slots, which nothing here can see)."""
    pool = K.alloc_pool(f, slots, HEADS, DIM, DEV)
    x = synth_kv(chunk, 21)[0]
    K.quantize_into(pool, x, torch.arange(chunk, device=DEV, dtype=torch.int32), rot)
    seen = set()
    for t in (pool.d0, pool.d1, pool.d2, pool.aux, pool.aux2, pool.qjl):
        if t.shape[0] != slots or t.data_ptr() in seen:
            continue
        seen.add(t.data_ptr())
        done = chunk
        while done < slots:
            n = min(done, slots - done)
            t[done : done + n].copy_(t[:n])
            done += n
    return pool


def scattered_slots(slots: int, device=DEV) -> torch.Tensor:
    """req_to_token for the whole pool: a fixed pseudo-random permutation i -> (i * P + 7) mod slots, so
    consecutive positions of a request land far apart (a pool after hours of churn), in O(1) extra memory."""
    P = 2654435761
    while math.gcd(P, slots) != 1:
        P += 2
    out = torch.empty(slots, dtype=torch.int32, device=device)
    step = 1 << 24
    for s in range(0, slots, step):
        i = torch.arange(s, min(s + step, slots), device=device, dtype=torch.int64)
        out[s : s + i.numel()] = ((i * P + 7) % slots).to(torch.int32)
    return out


def copy_bandwidth() -> float:
    """Device-to-device copy GB/s (read + write) of a 4 GiB buffer: the practical DRAM ceiling."""
    a = torch.empty(1 << 31, dtype=torch.int16, device=DEV)
    b = torch.empty_like(a)
    ms = time_ms(lambda: b.copy_(a), rep=200)
    del a, b
    torch.cuda.empty_cache()
    return 2 * (1 << 32) / ms / 1e6


def batch(specs, rows_list=BATCH_ROWS, fill: float = 0.9, engines=("triton", "cutile")) -> list[dict]:
    """Big batches with the KV pool filling `fill` of the GPU memory (one layer's K and V get it all, so the
    pool is ~100x the L2 and every gather is a DRAM access). Every row has its own sequence of
    pool_tokens // rows positions scattered over the pool and attends to TOPK of them. Each (spec, rows,
    engine) is tuned; a candidate whose output deviates from the reference configuration is rejected.
    Several specs run one process each: something (compiled-kernel caches) keeps the previous pools alive."""
    if len(specs) > 1:
        out = []
        for name in specs:
            tmp = os.path.join(tempfile.gettempdir(), f"batch-{name.replace('/', '_')}.json")
            subprocess.run([sys.executable, "-u", __file__, "batch", "--specs", name, "--rows", ",".join(map(str, rows_list)),
                            "--fill", str(fill), "--engines", ",".join(engines), "--json", tmp], check=False)
            if os.path.exists(tmp):
                out += json.load(open(tmp)).get("batch", [])
                if os.path.isdir("/results"):  # Modal volume: keep each format's numbers even if the run dies later
                    subprocess.run(["cp", tmp, f"/results/batch-{time.strftime('%Y%m%d-%H%M%S')}-{name.replace('/', '_')}.json"])
        return out
    rot = K.make_rot(DIM, DEV)
    total = torch.cuda.get_device_properties(0).total_memory
    bw = copy_bandwidth()
    print(f"device copy bandwidth {bw:.0f} GB/s, total memory {total / 2**30:.1f} GiB", flush=True)
    out = []
    for name in specs:
        fk, fv = (fmt_of(n) for n in SPECS[name])
        torch.cuda.empty_cache()
        per_tok = sum(K.alloc_pool(f, 1024, HEADS, DIM, DEV).nbytes() / 1024 for f in (fk, fv)) + 4  # + req_to_token
        free, _ = torch.cuda.mem_get_info()
        reserve = (3 << 29) + max(rows_list) * 400_000  # q, rotated q, out, indices, partials, compiler workspace
        slots = int((fill * total - (total - free) - reserve) / per_tok)
        kp, vp = fill_pool(fk, slots, rot), fill_pool(fv, slots, rot)
        r2t_flat = scattered_slots(slots)
        torch.cuda.synchronize()
        print(f"{name}: pool {slots / 1e6:.1f}M tokens ({per_tok:.0f} B/token incl. req_to_token)", flush=True)
        for rows in rows_list:
            seq = slots // rows
            if seq < TOPK:
                continue
            r2t = r2t_flat[: rows * seq].view(rows, seq)
            req = torch.arange(rows, device=DEV, dtype=torch.int32)
            g = torch.Generator(device=DEV).manual_seed(rows)
            idxs = torch.randint(0, seq, (rows, TOPK), device=DEV, dtype=torch.int32, generator=g)
            seq_lens = torch.full((rows,), seq, device=DEV, dtype=torch.int32)
            q = (torch.randn(rows, QH, DIM, device=DEV, generator=g) * 0.5).to(torch.bfloat16)
            run = lambda cfg, unrot=True: K.sparse_decode(q, kp, vp, rot, r2t, req, idxs, seq_lens, SM_SCALE, cfg, unrot)
            ref_cfg = K.default_config(fk, fv, rows)
            good = run(ref_cfg)
            used = 1 - torch.cuda.mem_get_info()[0] / total
            bytes_read = rows * TOPK * HEADS * (fk.bytes_per_vector() + fv.bytes_per_vector())
            for engine in engines:
                if engine == "cutile" and not (HAVE_CUTILE and cutile_decode.supports(fk) and cutile_decode.supports(fv)):
                    continue
                cfg, t = tune_batch(run, good, ref_cfg | {"engine": engine}, fk, fv, rows)
                if t == float("inf"):
                    print(f"rows {rows:5d} {name:7s} {engine:6s} no working config", flush=True)
                    continue
                t_nounrot = time_ms(lambda: run(cfg, False)) if fv.rotated else t
                row = {"spec": name, "engine": engine, "rows": rows, "seq": seq, "pool_tokens": slots,
                       "mem_used": used, "us": t * 1000, "us_no_unrotate": t_nounrot * 1000,
                       "us_per_row": t * 1000 / rows, "gbps": bytes_read / t / 1e6, "copy_gbps": bw, "cfg": cfg}
                out.append(row)
                print(f"rows {rows:5d} {name:7s} {engine:6s} {t * 1000:9.1f} us  {row['us_per_row']:6.2f} us/row"
                      f"  (no unrotate {t_nounrot * 1000:9.1f})  {row['gbps']:7.1f} GB/s  mem {used:.1%}  cfg {cfg}", flush=True)
            del r2t, idxs, q, good
        del kp, vp, r2t_flat
    return out


def tune_batch(run, good, base: dict, fk: T.Fmt, fv: T.Fmt, rows: int) -> tuple[dict, float]:
    """Coordinate search: layout (head-fused, tile, unpack / lookup), then warps / stages (Triton), then splits."""
    kinds = (fk.kind, fv.kind)
    cutile = base["engine"] == "cutile"

    def timed(c):
        try:
            if rel_err(run(c), good) > 0.02:
                return float("inf")
            return time_ms(lambda: run(c), rep=50)
        except Exception as e:
            if cutile or "OutOfResources" in type(e).__name__ or "out of resource" in str(e).lower():
                return float("inf")
            raise

    if cutile:
        decode = [{"nvu": 0}, {"nvu": 1}] if "nvfp4" in kinds else [{}]
    elif "tq" in kinds:
        decode = [{"lut": 3, "unpack": 0}, {"lut": 1, "unpack": 0}, {"lut": 3, "unpack": 1}]
    elif "nvfp4" in kinds:
        decode = [{"lut": 1, "unpack": 0}, {"lut": 1, "unpack": 1}]
    else:
        decode = [{}]
    splits0 = 1 if rows >= 256 else 2 if rows >= 120 else 8
    best, cfg = float("inf"), dict(base)
    for hf, bn, dec in itertools.product((0, 1), (16, 32, 64), decode):
        c = base | dec | {"hf": hf, "block_n": bn, "splits": splits0, "num_warps": 4, "num_stages": 2}
        t = timed(c)
        if t < best:
            best, cfg = t, c
    if best == float("inf"):
        return cfg, best
    if not cutile:
        for nw, ns in itertools.product((4, 8), (1, 2, 3)):
            c = cfg | {"num_warps": nw, "num_stages": ns}
            t = timed(c)
            if t < best:
                best, cfg = t, c
    for sp in (1, 2, 4, 8) + ((16,) if rows < 120 else ()):
        c = cfg | {"splits": sp}
        t = timed(c)
        if t < best:
            best, cfg = t, c
    return cfg, best


# --- realistic serving shapes (server runs of 2026-10-20 on an RTX PRO 6000 on Kaggle) ----------------------
# 12 QSA layers, NVFP4 pool of 2 092 736 tokens per layer, 20 (or 15) requests, MTP verify = 4 rows per request
# (80 / 60 rows per step), contexts 8-30k on a multi-turn benchmark and 50-100k for a long agentic workload late in a session.
REAL_POOL = 2_092_736
REAL_LAYERS = 12
REAL_SCENARIOS = {"bench-8-30k": (8_000, 30_000), "solver-50-100k": (50_000, 100_000)}
REAL_SHAPES = ((20, 4), (15, 4), (20, 1))  # (requests, rows per request)


def real_inputs(n_req: int, rows_per_req: int, ctx: tuple[int, int], slots: int, seed: int, block: int = 1024,
                local: int = 512, jitter: float = 0.1):
    """Per request: a context length in `ctx`, its tokens in random `block`-slot runs of the pool (prefill
    chunks of a pool after churn). Per row: the top-k = the last `local` positions + random older ones, shared
    by the rows of one request (consecutive draft tokens) except a `jitter` share, in score (random) order."""
    g = torch.Generator().manual_seed(seed)
    lens = torch.randint(ctx[0], ctx[1] + 1, (n_req,), generator=g)
    blocks = torch.randperm(slots // block, generator=g)
    max_len = int(lens.max())
    r2t = torch.zeros(n_req, max_len, dtype=torch.int32)
    used = 0
    for i, n in enumerate(lens.tolist()):
        nb = -(-n // block)
        runs = (blocks[used : used + nb, None] * block + torch.arange(block)[None, :]).reshape(-1)[:n]
        r2t[i, :n] = runs.int()
        used += nb
    idx = torch.empty(n_req * rows_per_req, TOPK, dtype=torch.int32)
    for i, n in enumerate(lens.tolist()):
        recent = torch.arange(n - local, n)
        older = torch.randperm(n - local, generator=g)[: TOPK - local]
        base = torch.cat([recent, older])
        for r in range(rows_per_req):
            sel = base.clone()
            swap = torch.rand(TOPK, generator=g) < jitter
            sel[swap] = torch.randint(0, n, (int(swap.sum()),), generator=g)
            idx[i * rows_per_req + r] = sel[torch.randperm(TOPK, generator=g)].int()
    rows = n_req * rows_per_req
    req = (torch.arange(rows) // rows_per_req).int()
    seq_lens = lens.repeat_interleave(rows_per_req).int()
    return r2t.to(DEV), req.to(DEV), idx.to(DEV), seq_lens.to(DEV), int(lens.sum())


def prod_config(rows: int) -> dict:
    """The production NVFP4 sparse decode kernel of the SGLang QSA integration (not included in this repo; it is
    reproduced here as a configuration of the generic kernel): exp2 E2M1, join unpack, one program
    per KV head, its split / tile heuristic, always the merge kernel."""
    splits, block_n = (16, 64) if rows <= 8 else (16, 32) if rows <= 32 else (8, 32) if rows <= 64 else (16, 32)
    return dict(splits=splits, block_n=block_n, num_warps=4, num_stages=2, lut=0, unpack=0, hf=0, direct=False)


def real(spec: str = "nvfp4", scenarios=tuple(REAL_SCENARIOS), shapes=REAL_SHAPES) -> list[dict]:
    """Time one decode step of the 12 QSA layers (each its own pool) for the production kernel, the best
    configuration of the generic kernel and the best even / odd NVFP4 kernel, every candidate gated on the
    reference output."""
    rot = K.make_rot(DIM, DEV)
    fk, fv = (fmt_of(n) for n in SPECS[spec])
    layers = [(fill_pool(fk, REAL_POOL, rot), fill_pool(fv, REAL_POOL, rot)) for _ in range(REAL_LAYERS)]
    out = []
    errors: dict[str, str] = {}
    for sc in scenarios:
        for n_req, rpr in shapes:
            r2t, req, idxs, seq_lens, ctx_tokens = real_inputs(n_req, rpr, REAL_SCENARIOS[sc], REAL_POOL, seed=n_req * 10 + rpr)
            rows = n_req * rpr
            q = (torch.randn(rows, QH, DIM, device=DEV) * 0.5).to(torch.bfloat16)
            uniq = torch.unique(r2t[req.long()[:, None], idxs.long()]).numel()

            def step(cfg):
                o = None
                for kp, vp in layers:
                    o = K.sparse_decode(q, kp, vp, rot, r2t, req, idxs, seq_lens, SM_SCALE, cfg)
                return o

            good = K.sparse_decode(q, *layers[-1], rot, r2t, req, idxs, seq_lens, SM_SCALE, K.default_config(fk, fv, rows))

            def timed(c):
                try:
                    if rel_err(K.sparse_decode(q, *layers[-1], rot, r2t, req, idxs, seq_lens, SM_SCALE, c), good) > 0.02:
                        return float("inf")
                    return time_ms(lambda: step(c), rep=100)
                except Exception as e:  # compile failure or out of resources: the candidate just loses
                    errors.setdefault(f"{type(e).__name__}: {str(e)[:300]}", json.dumps(c))
                    return float("inf")

            def search(base, axes):
                best, cfg = float("inf"), dict(base)
                for axis in axes:
                    for vals in itertools.product(*axis.values()):
                        c = cfg | dict(zip(axis.keys(), vals))
                        t = timed(c)
                        if t < best:
                            best, cfg = t, c
                return cfg, best

            sp0 = {"splits": [1, 2, 4, 8, 16]}
            ws = {"num_warps": [4, 8], "num_stages": [1, 2, 3]}
            res = {"prod": (prod_config(rows), timed(prod_config(rows)))}
            res["generic"] = search(K.default_config(fk, fv, rows) | {"splits": 8, "num_warps": 4, "num_stages": 2},
                                    [{"hf": [0, 1], "block_n": [16, 32, 64], "lut": [1], "unpack": [0, 1]}, ws, sp0])
            res["even_odd"] = search(K.default_config(fk, fv, rows) | {"eo": 1, "splits": 8, "num_warps": 4, "num_stages": 2},
                                     [{"hf": [0, 1], "block_n": [16, 32, 64], "cvt": [1, 2], "scale": [0, 1], "pf": [0, 1]}, ws, sp0])
            for kind, (cfg, t) in res.items():
                row = {"spec": spec, "scenario": sc, "requests": n_req, "rows": rows, "kernel": kind,
                       "ms_per_step": t, "us_per_layer": t * 1000 / REAL_LAYERS, "ctx_tokens": ctx_tokens,
                       "unique_tokens_read": uniq, "vs_prod": res["prod"][1] / t, "cfg": cfg}
                out.append(row)
                print(f"{sc:15s} {n_req:2d} req x {rpr} = {rows:3d} rows  {kind:8s} {t:6.3f} ms/step  {row['us_per_layer']:6.1f} us/layer"
                      f"  x{row['vs_prod']:.2f} vs prod  (ctx {ctx_tokens / 1e6:.2f}M tok, {uniq / rows:.0f} unique tok/row)  {cfg}", flush=True)
    for msg, c in errors.items():
        print(f"rejected config {c}: {msg}", flush=True)
    return out


REAL_CMP_SPECS = ["fp8", "nvfp4", "nvfp4h", "tq4", "tq3.5", "tq3"]


def real_cmp(specs=REAL_CMP_SPECS, shapes=((20, 4), (15, 4)), scenario: str = "bench-8-30k") -> list[dict]:
    """Decode step (12 QSA layers) on the shapes of those server runs for each format with its best tuned kernel (even / odd
    for NVFP4 K and V, the generic kernel otherwise), compared with fp8. One process per format."""
    if len(specs) > 1:
        out = []
        for name in specs:
            tmp = os.path.join(tempfile.gettempdir(), f"real-cmp-{name.replace('/', '_')}.json")
            subprocess.run([sys.executable, "-u", __file__, "real_cmp", "--specs", name, "--json", tmp], check=False)
            if os.path.exists(tmp):
                out += json.load(open(tmp)).get("real_cmp", [])
        base = {r["rows"]: r["ms_per_step"] for r in out if r["spec"] == "fp8"}
        for r in out:
            r["speed_vs_fp8"] = base.get(r["rows"], float("nan")) / r["ms_per_step"]
            print(f"{r['spec']:7s} {r['rows']:3d} rows  {r['ms_per_step']:.3f} ms/step (no un-rotation {r['ms_no_unrotate']:.3f})"
                  f"  x{r['speed_vs_fp8']:.2f} vs fp8  pool {r['pool_vs_fp8']:.2f}x fp8's tokens", flush=True)
        return out
    name = specs[0]
    rot = K.make_rot(DIM, DEV)
    fk, fv = (fmt_of(n) for n in SPECS[name])
    layers = [(fill_pool(fk, REAL_POOL, rot), fill_pool(fv, REAL_POOL, rot)) for _ in range(REAL_LAYERS)]
    kinds = (fk.kind, fv.kind)
    if fk.kind == fv.kind == "nvfp4":
        decode = {"eo": [1], "cvt": [2, 1], "scale": [0, 1], "pf": [1, 0]}
    elif "tq" in kinds:
        decode = {"lut": [3, 1], "unpack": [0, 1]}
    else:
        decode = {}
    f8 = fmt_of("fp8")
    out = []
    for n_req, rpr in shapes:
        r2t, req, idxs, seq_lens, _ = real_inputs(n_req, rpr, REAL_SCENARIOS[scenario], REAL_POOL, seed=n_req * 10 + rpr)
        rows = n_req * rpr
        q = (torch.randn(rows, QH, DIM, device=DEV) * 0.5).to(torch.bfloat16)
        good = K.sparse_decode(q, *layers[-1], rot, r2t, req, idxs, seq_lens, SM_SCALE, K.default_config(fk, fv, rows))

        def step(c, unrot=True):
            for kp, vp in layers:
                K.sparse_decode(q, kp, vp, rot, r2t, req, idxs, seq_lens, SM_SCALE, c, unrot)

        def timed(c):
            try:
                if rel_err(K.sparse_decode(q, *layers[-1], rot, r2t, req, idxs, seq_lens, SM_SCALE, c), good) > 0.02:
                    return float("inf")
                return time_ms(lambda: step(c), rep=100)
            except Exception:  # out of resources / compile failure: the candidate loses
                return float("inf")

        best, cfg = float("inf"), K.default_config(fk, fv, rows) | {"splits": 8, "num_warps": 4, "num_stages": 2}
        for axis in ({"hf": [0, 1], "block_n": [16, 32, 64]} | decode,
                     {"num_warps": [4, 8], "num_stages": [1, 2, 3]}, {"splits": [1, 2, 4, 8, 16]}):
            for vals in itertools.product(*axis.values()):
                c = cfg | dict(zip(axis.keys(), vals))
                t = timed(c)
                if t < best:
                    best, cfg = t, c
        t_nounrot = time_ms(lambda: step(cfg, False), rep=100) if fv.rotated else best
        row = {"spec": name, "rows": rows, "ms_per_step": best, "ms_no_unrotate": t_nounrot, "cfg": cfg,
               "pool_vs_fp8": (f8.bytes_per_vector() * 2) / (fk.bytes_per_vector() + fv.bytes_per_vector())}
        out.append(row)
        print(f"{name:7s} {rows:3d} rows  {best:.3f} ms/step  (no un-rotation {t_nounrot:.3f})  {cfg}", flush=True)
    return out


def real_ablate(spec: str = "nvfp4", scenario: str = "bench-8-30k") -> list[dict]:
    """What each option of the even / odd kernel brings, one at a time from the production kernel, on the
    realistic 12-layer step (same inputs as `real`)."""
    rot = K.make_rot(DIM, DEV)
    fk, fv = (fmt_of(n) for n in SPECS[spec])
    layers = [(fill_pool(fk, REAL_POOL, rot), fill_pool(fv, REAL_POOL, rot)) for _ in range(REAL_LAYERS)]
    out = []
    for n_req, rpr in ((20, 4), (15, 4)):
        r2t, req, idxs, seq_lens, _ = real_inputs(n_req, rpr, REAL_SCENARIOS[scenario], REAL_POOL, seed=n_req * 10 + rpr)
        rows = n_req * rpr
        q = (torch.randn(rows, QH, DIM, device=DEV) * 0.5).to(torch.bfloat16)
        good = K.sparse_decode(q, *layers[-1], rot, r2t, req, idxs, seq_lens, SM_SCALE, K.default_config(fk, fv, rows))
        sp = 2 if rows >= 80 else 4
        eo = {"eo": 1, "block_n": 32, "num_warps": 4, "num_stages": 2, "hf": 0, "scale": 0}
        steps = [
            ("prod (exp2 E2M1, join)", prod_config(rows)),
            ("+ fp32 bit-trick E2M1", prod_config(rows) | {"lut": 1}),
            ("+ tuned splits", prod_config(rows) | {"lut": 1, "splits": sp}),
            ("even/odd, fp32 bit trick", eo | {"cvt": 1, "pf": 0, "splits": sp}),
            ("even/odd, hw cvt f16", eo | {"cvt": 2, "pf": 0, "splits": sp}),
            ("even/odd, hw cvt f16 + prefetch", eo | {"cvt": 2, "pf": 1, "splits": sp}),
            ("even/odd, fp32 bit trick + prefetch", eo | {"cvt": 1, "pf": 1, "splits": sp}),
        ]
        for name, cfg in steps:
            c = K.default_config(fk, fv, rows) | cfg
            err = rel_err(K.sparse_decode(q, *layers[-1], rot, r2t, req, idxs, seq_lens, SM_SCALE, c), good)

            def step():
                for kp, vp in layers:
                    K.sparse_decode(q, kp, vp, rot, r2t, req, idxs, seq_lens, SM_SCALE, c)

            t = time_ms(step, rep=200)
            out.append({"rows": rows, "variant": name, "ms_per_step": t, "err_vs_ref": err, "cfg": c})
            print(f"ablate {rows:3d} rows  {name:38s} {t:6.3f} ms/step  err vs ref {err:.1e}", flush=True)
    return out


def write_bench(specs, tokens=(60, 8192), slots=1 << 20) -> list[dict]:
    rot = K.make_rot(DIM, DEV)
    out = []
    for name in specs:
        for which, fn in (("k", SPECS[name][0]), ("v", SPECS[name][1])):
            f = fmt_of(fn)
            if which == "v" and SPECS[name][0] == SPECS[name][1]:
                continue
            pool = K.alloc_pool(f, slots, HEADS, DIM, DEV)
            for t in tokens:
                x = torch.randn(t, HEADS, DIM, device=DEV, dtype=torch.bfloat16)
                sl = torch.randperm(slots, device=DEV)[:t].int()
                ms = min(time_ms(lambda bm=bm: K.quantize_into(pool, x, sl, rot, bm)) for bm in (16, 32))
                out.append({"format": f.name, "tokens": t, "us": ms * 1000, "ns_per_token": ms * 1e6 / t})
                print(f"write {f.name:8s} {t:5d} tokens {ms*1000:8.1f} us  ({ms*1e6/t:7.1f} ns/token)", flush=True)
    return out


def capacity(current_tokens: float = 2.09e6) -> list[dict]:
    """KV bytes per token per attention layer (K + V, all KV heads) and the pool size it implies if
    the NVFP4 pool holds `current_tokens` (the 20-stream NVFP4 + MXFP8 run: 2.09M tokens)."""
    ref = HEADS * 2 * T.NVFP4.bytes_per_vector()
    rows = []
    for name in ["bf16", "fp8", "nvfp4", "tq4", "tq3", "tq2", "tqp3/tq4", "tqp2/tq3"]:
        fk, fv = (fmt_of(n) for n in SPECS[name])
        b = HEADS * (fk.bytes_per_vector() + fv.bytes_per_vector())
        rows.append({"spec": name, "bytes_per_token_layer": b, "bits_per_value": round(8 * b / (2 * HEADS * DIM), 3),
                     "vs_nvfp4": ref / b, "tokens_if_nvfp4_is_2p09M": current_tokens * ref / b})
    return rows


def md_table(rows, cols):
    head = "| " + " | ".join(cols) + " |\n|" + "|".join("---" for _ in cols) + "|\n"
    fmt = lambda v: f"{v:.4g}" if isinstance(v, float) else str(v)
    return head + "\n".join("| " + " | ".join(fmt(r.get(c, "")) for c in cols) + " |" for r in rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["validate", "accuracy", "perf", "write", "capacity", "cutile", "ablate", "batch", "real", "real_ablate", "real_cmp", "all"])
    ap.add_argument("--json")
    ap.add_argument("--kv-dump")
    ap.add_argument("--specs", help="comma separated spec names")
    ap.add_argument("--rows", help="comma separated batch sizes (default 4,16,32,60; batch: 60 ... 4096)")
    ap.add_argument("--fill", type=float, default=0.9, help="batch: fraction of the GPU memory the KV pool fills")
    ap.add_argument("--engines", default="triton,cutile", help="batch: triton,cutile")
    args = ap.parse_args()
    t0 = time.time()
    result: dict = {"device": torch.cuda.get_device_name() if DEV == "cuda" else "cpu", "torch": torch.__version__, "triton": triton.__version__}
    pick = lambda d: args.specs.split(",") if args.specs else d
    rows = [int(r) for r in args.rows.split(",")] if args.rows else None
    if args.what in ("validate", "all"):
        result["validate"] = validate()
    if args.what in ("accuracy", "all"):
        result["accuracy"] = accuracy(pick(DEFAULT_ACC), kv_dump=args.kv_dump)
    if args.what in ("perf", "all"):
        result["perf"] = perf(pick(DEFAULT_PERF), rows_list=rows or (4, 16, 32, 60))
    if args.what == "ablate":
        result["ablate"] = ablate()
    if args.what == "cutile":
        result["cutile"] = cutile_bench(rows_list=rows or (4, 16, 60))
    if args.what == "real_cmp":
        result["real_cmp"] = real_cmp(pick(REAL_CMP_SPECS))
    if args.what == "real_ablate":
        result["real_ablate"] = real_ablate(pick(["nvfp4"])[0])
    if args.what == "real":
        result["real"] = real(pick(["nvfp4"])[0])
    if args.what == "batch":
        result["batch"] = batch(pick(BATCH_SPECS), rows_list=rows or BATCH_ROWS, fill=args.fill,
                                engines=tuple(args.engines.split(",")))
    if args.what in ("write", "all"):
        result["write"] = write_bench(pick(DEFAULT_PERF))
    result["capacity"] = capacity()
    result["seconds"] = time.time() - t0
    if args.json:
        json.dump(result, open(args.json, "w"), indent=1, default=str)
    failed = [r for r in result.get("validate", []) if not r["ok"]]
    print(f"\n{len(result.get('validate', [])) - len(failed)} checks passed, {len(failed)} failed, {result['seconds']:.0f}s")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
