"""CPU stand-in to verify placement, padding, bank reuse and dummy discard."""
from pathlib import Path
import importlib.util
import json
import sys
import types
import numpy as np
import torch

class Buffer:
    def __init__(self,x):
        self.data=x.contiguous().view(torch.uint16).numpy().copy()
        self.nbytes=self.data.nbytes
    def numpy_view(self):
        return self.data

class Pool:
    def __init__(self,rows):
        assert rows==32
        self.calls=0
    def upload(self,x,quantized):
        assert not quantized
        return Buffer(x.bfloat16())
    def mm(self,x,w,n,quantized):
        self.calls+=1
        weights=torch.from_numpy(w.data).view(torch.bfloat16).float()
        assert weights.shape[0]==n
        return x.float() @ weights.T

sys.modules["linear_backends"]=types.SimpleNamespace(NpuPool=Pool)
spec=importlib.util.spec_from_file_location("expert_npu",Path(__file__).with_name("expert_npu.py"))
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
torch.set_num_threads(1)
torch.manual_seed(6)
engines={mode:module.ExpertNpu(mode) for mode in ["baseline","slots32","fixed32"]}
checks=[]
for sizes in [[0,1,32,33],[31,32,33,64],[0,0,1,1],[96,3,0,17]]:
    x=torch.randn(sum(sizes),64).bfloat16()
    weights=[(torch.randn(64,64).bfloat16(),torch.randn(64,32).bfloat16()) for _ in sizes]
    outputs={}
    for mode,engine in engines.items():
        outputs[mode]=engine.forward(x,sizes,weights)
    for mode in ["slots32","fixed32"]:
        assert torch.equal(outputs[mode],outputs["baseline"])
    checks.append(dict(sizes=sizes,exact=True))
root=Path(__file__).resolve().parents[1]
(root/"scheduler-verification.json").write_text(json.dumps(dict(passed=True,checks=checks,
    scope="CPU stand-in validates schedule and buffer logic; hardware correctness evaluated separately."),indent=2)+"\n")
print("PASS: random schedule, tail padding, dummy discard, reused weight bank")
