"""Run the TurboQuant KV kernels' validation and benchmarks on one RTX PRO 6000 on Modal.

    modal run modal_bench.py                       # validate (a minute or two)
    modal run modal_bench.py --what accuracy
    modal run modal_bench.py --what perf --rows 4,16,60
    modal run modal_bench.py --what all            # everything, tuned (~15-25 min)
    modal run modal_bench.py --what batch          # 60..4096 rows, KV pool at 90% of the memory
    modal run modal_bench.py --what batch --specs nvfp4 --rows 1024 --extra "--engines triton --fill 0.5"

Results land in results/<what>-<timestamp>.json. No model is loaded: the data
is synthetic (or a --kv-dump .pt taken from a real run, uploaded with the call).
"""

from __future__ import annotations

import pathlib
import subprocess
import sys
import tempfile
import time

import modal

HERE = pathlib.Path(__file__).parent
OUT_JSON = str(pathlib.Path(tempfile.gettempdir(), "out.json"))
GPU = "RTX-PRO-6000"  # the card the numbers in the README were measured on (sm_120)

# Official CUDA 13.1 devel image (nvcc, ptxas and the tile compiler for sm_120 included) + torch built for CUDA 13.
BASE = "nvidia/cuda:13.1.0-devel-ubuntu24.04"
base = (
    modal.Image.from_registry(BASE, add_python="3.12")
    .pip_install("torch==2.9.0", "numpy", index_url="https://download.pytorch.org/whl/cu130",
                 extra_index_url="https://pypi.org/simple")
    .env({"CUDA_HOME": "/usr/local/cuda", "PATH": "/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"})
)
# load_advanced_indexing (gathered pool rows) needs tileiras >= 13.3: cuda-tile looks for the pip one first.
# 13.3 matches the driver (UMD 13.3 on Modal's 610.57).
image_ct = base.pip_install("cuda-tile[tileiras]", "cuda-toolkit[nvcc,nvvm,tileiras]==13.3.1").add_local_dir(HERE, "/root/tq", ignore=["results", "__pycache__", "*.pyc"])
app = modal.App("turboquant-kv-bench", image=image_ct)
# Every run also lands here, so a detached run (`modal run --detach`) survives the client losing its connection:
#   modal volume get turboquant-results <what>-<stamp>.json results/
results = modal.Volume.from_name("turboquant-results", create_if_missing=True)


def _run(what: str, specs: str, rows: str, kv_dump: bytes, extra: str = "") -> dict:
    import json

    cmd = [sys.executable, "-u", "bench.py", what, "--json", OUT_JSON] + (["--rows", rows] if rows else []) + extra.split()
    if specs:
        cmd += ["--specs", specs]
    if kv_dump:
        pathlib.Path(tempfile.gettempdir(), "kv.pt").write_bytes(kv_dump)
        cmd += ["--kv-dump", str(pathlib.Path(tempfile.gettempdir(), "kv.pt"))]
    subprocess.run(["nvidia-smi"], check=False)
    subprocess.run([sys.executable, "-c", "from cuda.tile._compile import _find_pip_tileiras as f; import subprocess; p=f();"
                    "print('tileiras', p, subprocess.run([p, '--version'], capture_output=True, text=True).stdout[-120:] if p else '')"],
                   check=False)
    subprocess.run([sys.executable, "-c", "import torch,triton;print('torch',torch.__version__,'cuda',torch.version.cuda,'triton',triton.__version__,"
                    "torch.cuda.get_device_name(),torch.cuda.get_device_capability())"], check=False)
    code = subprocess.run(cmd, cwd="/root/tq").returncode
    out = json.load(open(OUT_JSON)) if pathlib.Path(OUT_JSON).exists() else {}
    out["exit_code"] = code
    name = f"{what}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    pathlib.Path("/results", name).write_text(json.dumps(out, indent=1))
    results.commit()
    print(f"volume turboquant-results: {name}", flush=True)
    return out


@app.function(gpu=GPU, timeout=8 * 3600, image=image_ct, volumes={"/results": results})
def run_ct(what: str, specs: str = "", rows: str = "", kv_dump: bytes = b"", extra: str = "") -> dict:
    return _run(what, specs, rows, kv_dump, extra)


@app.local_entrypoint()
def main(what: str = "validate", specs: str = "", rows: str = "", kv_dump: str = "", extra: str = ""):
    import json

    data = pathlib.Path(kv_dump).read_bytes() if kv_dump else b""
    fn = run_ct  # the image with cuda-tile: validate checks the cuTile kernel too, batch and cutile time it
    out = fn.remote(what, specs, rows, data, extra)
    dst = HERE / "results"
    dst.mkdir(exist_ok=True)
    path = dst / f"{what}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"\nsaved {path}  (exit code {out.get('exit_code')})")
    if out.get("exit_code"):
        raise SystemExit(out["exit_code"])
