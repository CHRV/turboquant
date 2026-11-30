"""Nsight Compute on the RTX PRO 6000 (Modal): profile the decode kernels of one configuration.

    modal run modal_profile.py --args "nvfp4 1024 '{\"hf\":1,\"block_n\":16,\"splits\":1}' '{\"hf\":1,\"block_n\":32,\"splits\":1,\"nvu\":1}'"

Prints the ncu details page (speed of light, memory, warp stall reasons) of the decode kernels; the full
report lands in results/<name>.ncu-rep (not committed: ~125 MB).
"""

import pathlib
import shlex
import subprocess
import tempfile
import time

import modal

HERE = pathlib.Path(__file__).parent
PROF_BASE = str(pathlib.Path(tempfile.gettempdir(), "prof"))
image = (
    modal.Image.from_registry("nvidia/cuda:13.1.0-devel-ubuntu24.04", add_python="3.12")
    .run_commands("apt-get update && apt-get install -y --no-install-recommends cuda-nsight-compute-13-1 || true")
    .pip_install("torch==2.9.0", "numpy", index_url="https://download.pytorch.org/whl/cu130",
                 extra_index_url="https://pypi.org/simple")
    .pip_install("cuda-tile[tileiras]", "cuda-toolkit[nvcc,nvvm,tileiras]==13.3.1")
    .env({"CUDA_HOME": "/usr/local/cuda", "PATH": "/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"})
    .add_local_dir(HERE, "/root/tq", ignore=["results", "__pycache__", "*.pyc"])
)
app = modal.App("turboquant-kv-profile", image=image)


@app.function(gpu="RTX-PRO-6000", timeout=3600)
def profile(args: str) -> tuple[str, bytes]:
    ncu = subprocess.run("ls /usr/local/cuda/bin/ncu /opt/nvidia/nsight-compute/*/ncu 2>/dev/null | head -1",
                         shell=True, capture_output=True, text=True).stdout.strip()
    if not ncu:
        return "ncu not found in the image", b""
    cmd = [ncu, "--set", "full", "--clock-control", "none", "-k", "regex:_decode", "-s", "2", "-c", "4", "-o", PROF_BASE, "-f",
           "python", "profile_one.py", *shlex.split(args)]
    r = subprocess.run(cmd, cwd="/root/tq", capture_output=True, text=True)
    log = r.stdout[-6000:] + r.stderr[-4000:]
    rep = pathlib.Path(PROF_BASE + ".ncu-rep")
    if rep.exists():
        page = subprocess.run([ncu, "-i", str(rep), "--page", "details", "--section", "SpeedOfLight",
                               "--section", "MemoryWorkloadAnalysis", "--section", "WarpStateStats",
                               "--section", "Occupancy", "--section", "LaunchStats"],
                              capture_output=True, text=True).stdout
        return log + "\n" + page, rep.read_bytes()
    return log, b""


@app.local_entrypoint()
def main(args: str):
    text, rep = profile.remote(args)
    print(text)
    if rep:
        dst = HERE / "results" / f"profile-{time.strftime('%Y%m%d-%H%M%S')}.ncu-rep"
        dst.write_bytes(rep)
        print(f"saved {dst}")
