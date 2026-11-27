"""Wait for existing classification CPU jobs, then run isolated comparisons."""
from pathlib import Path
import os
import subprocess
import time

root=Path(__file__).resolve().parents[1]
old=Path(os.environ["NPU_WORK_ROOT"])
results=Path(os.environ["NPU_RESULTS_ROOT"])
results.mkdir(parents=True,exist_ok=True)
env=dict(os.environ,XDG_CACHE_HOME=str(old/"cache"),TMPDIR=str(old/"temp"))

def existing_classifiers():
    found=[]
    for path in Path("/proc").iterdir():
        if not path.name.isdigit():
            continue
        try:
            if path.stat().st_uid!=os.getuid():
                continue
            args=(path/"cmdline").read_bytes().split(b"\0")
            if any(arg.endswith((b"/phi_gt",b"/granite_gt.py")) for arg in args[:3]):
                found.append(int(path.name))
        except (FileNotFoundError,PermissionError,ProcessLookupError):
            pass
    return found

while True:
    busy=existing_classifiers()
    if not busy:
        break
    print("Waiting for existing classification processes",busy,flush=True)
    time.sleep(15)

for model in ["granite","phi"]:
    for mode in ["baseline","slots32","fixed32"]:
        out=results/f"{model}-{mode}"
        log=results/f"{model}-{mode}.log"
        if out.exists() or log.exists():
            raise FileExistsError(out)
        command=["bash",os.environ["NPU_RUNNER"],"python",
            str(root/"code"/f"{model}_worker.py"),"--mode",mode,"--output",str(out)]
        print("Running",model,mode,flush=True)
        with log.open("w") as file:
            result=subprocess.run(command,env=env,cwd=old,stdout=file,stderr=subprocess.STDOUT)
        if result.returncode:
            print(log.read_text()[-3000:],flush=True)
            raise SystemExit(result.returncode)
        print("Complete",model,mode,flush=True)
