# Sparse-decode kernels for a quantized KV cache: NVFP4 and TurboQuant on an RTX PRO 6000

This repository holds Triton kernels (plus a cuTile port) for the fused sparse attention decode step and for the KV write
path, and the benchmarks that measure them. The setting is an SGLang server on an RTX PRO 6000 (Blackwell, sm_120)
whose sparse-attention layers ("QSA" in the serving patch) read a KV cache stored in NVFP4 (4-bit E2M1 values with an E4M3
scale per block of 16). TurboQuant (Zandieh et al., 2025) is a different way to quantize vectors: rotate each vector with
a random orthogonal matrix, then store each coordinate as an index into a Lloyd-Max codebook for N(0, 1) plus one fp16
scale per vector. The two questions were: can the NVFP4 decode kernel be made faster, and does TurboQuant beat NVFP4 on
speed, accuracy or cache capacity?

This work was done with AI coding agents (Claude Code) under the direction of the repository owner, who ran the
measurements and validated the results.

## Results

Decode step of the 12 sparse-attention layers, in ms per step, on shapes taken from server runs of 2026-10-20: each layer
has its own NVFP4 pool of 2 092 736 tokens, 20 requests x 4 MTP (multi-token prediction) verify rows, contexts of 8-30k
tokens, top-k 2048 per row. K/V contents and the exact top-k are synthetic. Each kernel is gated on the reference output
before it is timed.

| kernel | 80 rows (20 req) | 60 rows (15 req) | 20 rows (no MTP) |
|---|---|---|---|
| production NVFP4 kernel (see note) | 1.76 | 1.40 | 0.55 |
| generic kernel, tuned (bit-trick E2M1) | 1.16 | 0.90 | 0.41 |
| **even / odd kernel** (`_decode_nvfp4_eo`), tuned | **0.93** (x1.88) | **0.64** (x2.20) | **0.38** (x1.45) |

Note: the production kernel is part of the SGLang QSA integration and is not included here. Its baseline row is measured
with `prod_config` in `bench.py`, which reproduces its design (exp2-based E2M1 decode, `tl.join` nibble unpack, one program
per KV head, its split / tile heuristic) as a configuration of the kernels in this repository. In the server profile of
the same run, QSA attention took 2.1 ms/step at ~80 rows, against 1.76 measured here.

Other results:

- **Validation:** 31/31 checks pass on GPU. The quantize kernels are bit-exact against the pure-torch spec, and the decode
  kernels match the spec within 0.2-0.4% for every format (3.5-bit, NVFP4+Hadamard and prod included).
- **Effect on the whole step:** on the whole decode step (~40 ms at 80 rows in the server profile of that run) the
  kernel gain is ~0.8 ms, about 2% of throughput.
- **TurboQuant against NVFP4:** TurboQuant does not beat NVFP4 on speed (tq4 is +40% decode time over nvfp4). tq4 matches
  NVFP4+Hadamard in accuracy on synthetic data with fewer bits (4.06 vs 4.5) and +11% pool tokens. On real K/V (see below)
  the three 4-bit formats have the same error, about 3.5x fp8's, so the synthetic accuracy advantage of the rotation did
  not carry over.
- **cuTile:** the untuned cuTile port gives identical outputs (rel err <= 5e-5) but is 1.2-1.9x slower than Triton.
- **Serving check:** with the v2 NVFP4 kernel in the patched server (4 clients): 43 turns, 0 errors, MTP accept length
  2.55 (2.46-2.48 the night before).

The raw numbers are in `results/*.json` (the full run is `all-20261020-171828.json`; the table above is
`real-20261020-183050.json`).

## Method

**Formats** (`tq.py`, pure torch, the spec every kernel is checked against): bf16, fp8, NVFP4 (optionally with a
Hadamard rotation of K and V), TurboQuant 2 / 3 / 3.5 / 4 bits (MSE codebook, optional renorm so that ||x_hat|| = ||x||,
optional QJL "prod" keys). Attention never needs the dequantized vector: q.k = (qR).(kR), so TurboQuant decode runs in the
rotated domain, with q rotated once per step and the output rotated back once per step.

**Kernels** (`kernels.py`, Triton): one decode kernel serves every format (constexpr K_FMT / V_FMT), with grid
(query row, KV head or 1 when head-fused, token split) and a second kernel that merges the per-split partial softmax
states. Only the per-token dequantization differs between formats. `cutile_decode.py` is the same kernel in cuTile Python.
Shapes: 2 KV heads, head dim 256, 24 query heads (GQA group 12), top-k 2048. Each format is tuned separately by a coordinate
search (layout, tile, warps and stages, splits), and every candidate is gated against the default configuration.

**The even / odd trick:** in the NVFP4 pool, byte i holds coordinates 2i (low nibble) and 2i+1 (high nibble), so the low
nibbles of a row are its even coordinates in order. QK^T = q_even k_even^T + q_odd k_odd^T, with q loaded at stride 2, and
P V is two accumulators written back interleaved: the dequantized tile is never re-arranged. The E4M3 x E2M1 product is
exact in fp16, so the hardware conversion `cvt.rn.f16x2.e2m1x2` and fp16 dots lose nothing.

What each change brings (`real_ablate`, 8-30k contexts, ms per step):

| | 80 rows | 60 rows |
|---|---|---|
| production: exp2 E2M1, join | 1.755 | 1.461 |
| E2M1 by bit placement in fp32 (x 2^126) | 1.185 | 0.943 |
| even / odd halves (no join / reshape), fp32 bit trick | 1.209 | 0.805 |
| + hardware `cvt.rn.f16x2.e2m1x2`, everything in fp16 | 0.994 | 0.670 |
| + prefetch of the next block's top-k positions and slots | **0.928** | **0.639** |

Output vs the reference configuration: 1e-4 relative. All even / odd variants pass `validate` against the torch spec
(hardware cvt, prefetch, head-fused, one split, both scale paths, tiles 16/32/64), for NVFP4 and NVFP4+Hadamard. Results
are the same within 3% for contexts of 50-100k (the step reads 2048 tokens per row whatever the context length).

**Data:** no model is loaded. The default data is synthetic (heavy-outlier keys, logit std 1 / 2 / 4). The realistic-shape
runs (`real*`) put each request's tokens in 1024-slot runs scattered over the pool, with top-k = the last 512 positions +
older ones, shared by the 4 rows of a request except 10%. `bench.py accuracy --kv-dump kv.pt` accepts real K/V (see the
file format in the `bench.py` docstring).

## Reproduce

The commands below run the benchmarks on one RTX PRO 6000 on [Modal](https://modal.com) (a Modal account and the
`modal` CLI are needed). From the repository root:

```
modal run modal_bench.py --what validate|accuracy|perf|write|cutile|ablate|all
            [--specs tq4,nvfp4h] [--rows 4,16,60] [--kv-dump kv.pt]
modal run modal_bench.py --what real          # the headline table
modal run modal_bench.py --what real_ablate   # the ablation table
modal run modal_bench.py --what real_cmp      # the comparison against fp8
modal run modal_bench.py --what batch         # 60..4096 rows, KV pool at 90% of the memory
```

Image `nvidia/cuda:13.1.0-devel-ubuntu24.04`, torch 2.9.0+cu130, Triton 3.5.0, cuda-tile with `tileiras` 13.3.1, driver
610.57, RTX PRO 6000 (sm_120). A run takes from about a minute (`validate`) to 15-25 minutes (`all`, tuned). Results are
written to `results/<what>-<timestamp>.json` and also to a Modal volume (`turboquant-results`), so a detached run
(`modal run --detach`) survives a lost connection. `modal_profile.py` runs Nsight Compute on one configuration (its
report is large, about 125 MB, and is not part of this repository).

Files: `tq.py` (pure-torch spec), `kernels.py` (Triton), `cutile_decode.py` (cuTile port), `bench.py` (validation and
benchmarks), `modal_bench.py` and `modal_profile.py` (Modal entry points), `profile_one.py` (one decode call for Nsight
Compute), `results/` (JSON of the runs). Dependencies are listed in `pyproject.toml`.

## Detailed results

### Accuracy (relative error of the attention output, synthetic data)

| format | bits/value | std 1 | std 2 | std 4 |
|---|---|---|---|---|
| fp8 | 8 | 0.060 | 0.096 | 0.123 |
| nvfp4 (current) | 4.5 | 0.114 | 0.137 | 0.162 |
| nvfp4 + Hadamard | 4.5 | 0.100 | 0.110 | 0.123 |
| tq4 | 4.06 | 0.101 | 0.110 | 0.123 |
| tq4 renorm | 4.06 | 0.099 | 0.104 | 0.112 |
| K tq4 / V nvfp4 | 4.3 | 0.096 | 0.106 | 0.120 |
| tq3.5 | 3.56 | 0.153 | 0.166 | 0.181 |
| tq3.5 renorm | 3.56 | 0.151 | 0.158 | 0.168 |
| tq3 | 3.06 | 0.193 | 0.208 | 0.229 |
| tq2 | 2.06 | 0.364 | 0.415 | 0.452 |
| K qjl-3 / V tq4 | 4.1 | 0.104 | 0.118 | 0.134 |

- The error grows with logit sharpness for NVFP4 (the outlier channels dominate the 16-element block scale);
  a rotation removes most of it (nvfp4h and tq4 are flat across std).
- QJL keys (TurboQuant_prod) are worse than plain MSE keys at the same bits: not worth the extra kernel.
- Renorm (rescale so ||x_hat|| = ||x||) helps a little, most at high std.

### Decode time (µs per layer, 60 rows, tuned; main kernel + merge + query rotation + output un-rotation)

| format | µs | GB/s | pool tokens vs NVFP4 |
|---|---|---|---|
| bf16 | 150 | 1682 | 0.28x |
| fp8 | 96 | 1307 | 0.56x |
| nvfp4 | 101 | 699 | 1.00x |
| nvfp4 + Hadamard | 125 | 567 | 1.00x |
| tq4 | 141 (128 without un-rotation) | 452 | 1.11x |
| tq3.5 | 151 | 372 | 1.26x |
| tq3 | 160 | 302 | 1.47x |
| tq2 | 129 | 251 | 2.18x |
| K qjl-3 / V tq4 | 216 | 298 | |

At fewer rows (4 / 16 / 32) the order is the same: nvfp4 22 / 47 / 69, nvfp4h 43 / 67 / 89, tq4 45 / 67 / 92,
tq3.5 47 / 73 / 101.

Bytes per vector (D=256): bf16 512, fp8 256, nvfp4 144, tq4 130, tq3.5 114, tq3 98, tq2 66.

### Write path (quantize + store, µs)

60 tokens (one decode step, 20 streams x 3): nvfp4 8, nvfp4h 14, tq4/3.5/3/2 12, prod 22. 8192 tokens (prefill chunk):
nvfp4 21, nvfp4h 47, tq 33, prod 102. Negligible next to decode.

### Findings

- **TurboQuant does not beat NVFP4 on speed.** The codebook lookup (polynomial in sign-magnitude form, because gathers
  were 2x slower) and bit-plane unpack cost ALU that NVFP4's E2M1 does in a few bit operations. tq4 is +40% over nvfp4.
- **tq4 matches NVFP4+Hadamard in accuracy with fewer bits (4.06 vs 4.5) and +11% pool.** The gain in accuracy comes
  from the rotation, not from the Lloyd-Max codebook: NVFP4+Hadamard gets most of it for +23% decode time and nothing in
  capacity.
- **tq3.5 buys +26% pool tokens but loses accuracy** (0.153 vs 0.114 at std 1): only worth it if the pool is the bottleneck.
- Rotation of q is paid once per step; the un-rotation of V can be folded into o_proj (the ~13 µs "no un-rotate" gap),
  not done here.
- Triton: `tl.join`-based nibble unpack miscompiles at BLOCK_N=16 on this stack but is right and ~2x faster than byte
  gather at BLOCK_N>=32 (the tuner gates every candidate against the default config). Fast E2M1 via bit placement into
  the fp32 exponent/mantissa and multiply by 2^126 sped up NVFP4 decode by ~28% (140 -> 101 µs); this is the change worth
  porting to a production NVFP4 decode kernel.
- **cuTile Python**: works on RTX PRO 6000 and gives identical outputs (rel err <= 5e-5), but the untuned port is 1.2-1.9x
  slower than Triton (60 rows: bf16 244 vs 150 µs, nvfp4 646 vs 346, tq4 508 vs 390 with the same gather-style unpack).
  No join/split, so no equivalent of the fast unpack.
- FlashInfer baseline not run.

### Against fp8 (`--what real_cmp`, `--what accuracy`)

Speed on the shapes of the headline table (12 layers, ms/step, each format with its best tuned Triton kernel; fp8 = the
generic kernel, not the production fp8 path). Error = attention output vs bf16, as a multiple of fp8's error (synthetic
K/V).

| format | pool tokens vs fp8 | 80 rows | 60 rows | speed vs fp8 | error / fp8's (std 1 / 2 / 4) |
|---|---|---|---|---|---|
| fp8 | 1.00x | 1.156 | 0.791 | 1.00x | 1.00 / 1.00 / 1.00 |
| nvfp4 (even / odd) | 1.78x | 0.923 | 0.640 | 1.25x | 1.90 / 1.42 / 1.32 |
| nvfp4 + Hadamard | 1.78x | 1.285 (1.130 un-rotation in o_proj) | 0.952 (0.824) | 0.90x (1.02x) | 1.67 / 1.14 / 1.00 |
| tq4 renorm | 1.97x | 1.794 (1.631) | 1.381 (1.261) | 0.64x (0.71x) | 1.66 / 1.08 / 0.91 |
| tq3.5 renorm | 2.25x | 1.927 (1.777) | 1.530 (1.412) | 0.60x | 2.52 / 1.64 / 1.36 |
| tq3 | 2.61x | 1.918 (1.754) | 1.518 (1.426) | 0.60x | 3.22 / 2.16 / 1.85 |

(tq speeds measured without renorm; renorm only changes the stored scale.)

### On real K/V (2026-10-20, Kaggle, patched production server)

A patched SGLang server dumped the bf16 pre-quantization K/V, the queries and the QSA top-k of layers 3, 23 and 47 while
replaying 4 logged sessions from ~30k tokens of context (352k tokens, 4154 query rows per layer). A separate script then
compared each format's attention output with the bf16 one (`results/kvdump_accuracy-20261020.json`; neither the patch
nor that script nor the dump is included here). Mean relative error (x fp8's):

| layer | fp8 | nvfp4 | nvfp4h | tq4 renorm |
|---|---|---|---|---|
| 3 | 0.0166 | 0.0592 (x3.57) | 0.0590 (x3.56) | 0.0581 (x3.50) |
| 23 | 0.0128 | 0.0447 (x3.50) | 0.0447 (x3.50) | 0.0452 (x3.54) |
| 47 | 0.0159 | 0.0573 (x3.60) | 0.0518 (x3.25) | 0.0543 (x3.41) |

The real keys (after k_norm) have none of the synthetic outlier channels: the rotation buys nothing (except a little on
layer 47), and the three 4-bit formats are equal, ~3.5x fp8's error. The synthetic tables above overstated the
rotation's benefit. Conclusion for that deployment: keep NVFP4 with the v2 kernel; fp8 is the only way to more precision.

## Limitations

- Synthetic KV for everything except the real-K/V table above. Run with `--kv-dump` on real K/V before deciding anything.
- Accuracy numbers are of the attention output only, not of the model (no quality-vs-accuracy mapping yet).
- The speed baseline is a reproduction of the production kernel as a configuration of the kernels here (see the note under
  the headline table), and the serving numbers (server profile, 43 turns, MTP accept length) come from a patched server
  that is not part of this repository.
- Measured on one GPU model, one software stack (torch 2.9.0+cu130, Triton 3.5.0) and one set of shapes (2 KV heads,
  D=256, top-k 2048). The cuTile port is untuned, so the comparison with Triton says little about cuTile's ceiling.
- FlashInfer baseline not run.
- Triton 3.8's CPU interpreter has a broken bf16 dot (`TQ_FP32_DOT=1`) and truncates fp32->fp8; the NVFP4 mismatches seen
  there are interpreter artifacts, the GPU is bit-exact.
