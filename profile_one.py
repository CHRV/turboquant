"""One decode call per engine on a pool far larger than L2, for Nsight Compute:

    ncu --set full -k regex:decode python profile_one.py nvfp4 1024 '{"hf":1,"block_n":16,"splits":1}'

argv: spec, rows, Triton cfg overrides (JSON), cuTile cfg overrides (JSON, optional).
"""

import json
import sys

import torch

import bench as B
import kernels as K

spec, rows = sys.argv[1], int(sys.argv[2])
tcfg = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
ccfg = json.loads(sys.argv[4]) if len(sys.argv) > 4 else None
fk, fv = (B.fmt_of(n) for n in B.SPECS[spec])
rot = K.make_rot(B.DIM, B.DEV)
slots = 1 << 25  # 32M tokens: ~10 GB of NVFP4 K+V, 150x the L2
kp, vp = B.fill_pool(fk, slots, rot), B.fill_pool(fv, slots, rot)
seq = slots // rows
r2t = B.scattered_slots(slots)[: rows * seq].view(rows, seq)
req = torch.arange(rows, device=B.DEV, dtype=torch.int32)
idxs = torch.randint(0, seq, (rows, B.TOPK), device=B.DEV, dtype=torch.int32)
seq_lens = torch.full((rows,), seq, device=B.DEV, dtype=torch.int32)
q = (torch.randn(rows, B.QH, B.DIM, device=B.DEV) * 0.5).to(torch.bfloat16)
for cfg in [K.default_config(fk, fv, rows) | tcfg] + ([K.default_config(fk, fv, rows) | {"engine": "cutile"} | ccfg] if ccfg is not None else []):
    for _ in range(3):  # first call compiles; ncu -c picks the launches
        K.sparse_decode(q, kp, vp, rot, r2t, req, idxs, seq_lens, B.SM_SCALE, cfg)
    torch.cuda.synchronize()
    print("ran", cfg, flush=True)
