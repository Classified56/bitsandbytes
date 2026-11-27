"""Capture driver command progress for one owned, warmed prefill process."""
import json
import os
from pathlib import Path
import signal
import subprocess
import time

code = Path(__file__).resolve().parent
root = Path(os.environ["CAPTURE_DIR"])
root.mkdir(parents=True, exist_ok=False)
os.chdir(os.environ["PHI_RUNTIME_DIR"])
env = dict(os.environ, CAPTURE_DIR=str(root), XDG_CACHE_HOME=str(Path.cwd()/"cache"),
           TMPDIR=str(Path.cwd()/"temp"))
work = subprocess.Popen(["bash", os.environ["NPU_RUNNER"],
    "python",str(code/"workload.py"),"npu","4","0"],env=env,stdout=(root/"workload.log").open("w"),stderr=subprocess.STDOUT)
sampler = None
try:
    deadline = time.monotonic()+180
    while not (root/"ready.json").exists():
        if work.poll() is not None or time.monotonic()>deadline:
            raise RuntimeError("Workload failed to become ready")
        time.sleep(.1)
    ready=json.loads((root/"ready.json").read_text())
    assert ready["pid"] == work.pid
    env["TARGET_PID"]=str(work.pid)
    sampler=subprocess.Popen(["taskset","-c","6",os.environ["NPU_SAMPLER"],
        str(root/"samples.bin"),"10000","90"],env=env,
        stderr=(root/"sampler.log").open("w"))
    time.sleep(.5)
    if sampler.poll() is not None:
        raise RuntimeError("Sampler exited early")
    (root/"go").touch()
    assert work.wait(timeout=120)==0
finally:
    if work.poll() is None:
        work.terminate()
        work.wait(timeout=10)
    if sampler is not None and sampler.poll() is None:
        sampler.send_signal(signal.SIGINT)
        assert sampler.wait(timeout=10)==0
