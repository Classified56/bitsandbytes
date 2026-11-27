"""Independent PID-filtered trace of Phi's fixed-budget benchmark request."""
from pathlib import Path
import json
import os
import signal
import subprocess
import time
base=Path(__file__).resolve().parents[1]
root=Path(os.environ["TRACE_OUTPUT"])
root.mkdir(exist_ok=False)
case=root/"case"
old=Path(os.environ["NPU_WORK_ROOT"])
env=dict(os.environ,XDG_CACHE_HOME=str(old/"cache"),TMPDIR=str(old/"temp"))
command=["bash",os.environ["NPU_RUNNER"],"python",
    str(base/"code/phi_worker.py"),"--mode","fixed32","--lengths","256",
    "--runs","1","--warmups","1","--output",str(case)]
work=subprocess.Popen(command,cwd=old,env=env,stdout=(root/"workload.log").open("w"),stderr=subprocess.STDOUT)
sampler=None
try:
    deadline=time.monotonic()+180
    while not (case/"configuration.json").exists():
        if work.poll() is not None or time.monotonic()>deadline:
            raise RuntimeError("Phi did not start")
        time.sleep(.1)
    pid=json.loads((case/"configuration.json").read_text())["pid"]
    assert pid==work.pid
    env["TARGET_PID"]=str(pid)
    sampler=subprocess.Popen(["taskset","-c","6",os.environ["NPU_SAMPLER"],
        str(root/"samples.bin"),"10000","180"],env=env,stderr=(root/"sampler.log").open("w"))
    assert work.wait(timeout=160)==0
finally:
    if work.poll() is None:
        work.terminate();work.wait(timeout=10)
    if sampler and sampler.poll() is None:
        sampler.send_signal(signal.SIGINT)
        assert sampler.wait(timeout=10)==0
