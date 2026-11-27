"""Compare two controlled inputs using the same NPU contexts and public budgets."""
import os
from pathlib import Path
import json
import time
from types import MethodType
os.sched_setaffinity(0,[0,1,2,3])
for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[name]="4"
import numpy as np
import torch
import transformers
transformers.utils.import_utils._torchvision_available=False
transformers.utils.import_utils._librosa_available=False
from transformers import AutoModelForCausalLM,AutoTokenizer
from expert_npu import ExpertNpu
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
out=Path(os.environ["CAPTURE_DIR"])
checkpoint=os.environ.get("GRANITE_MODEL_DIR","ibm-granite/granite-3.1-1b-a400m-instruct")
model=AutoModelForCausalLM.from_pretrained(checkpoint,dtype=torch.bfloat16,
    attn_implementation="eager",local_files_only=True).eval()
tokenizer=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
engine=ExpertNpu("baseline")
def forward(layer,x):
    flat=x.flatten(0,1)
    _,indices,gates,sizes,logits=layer.router(flat)
    weights=[(layer.input_linear.weight[i],layer.output_linear.weight[i]) for i in range(32)]
    result=engine.forward(flat[indices],sizes,weights)
    return torch.zeros_like(flat).index_add_(0,indices,result*gates[:,None]).view_as(x),logits
for layer in model.model.layers:
    layer.block_sparse_moe.forward=MethodType(forward,layer.block_sparse_moe)
texts=[
 "Describe how water moves through a river valley and how the seasons affect the landscape. "*20,
 "Explain how a telescope collects light from distant stars and why different wavelengths reveal different properties of the sky. "*20]
inputs=[torch.tensor([tokenizer.encode(s,add_special_tokens=False)[:256]]) for s in texts]
assert all(x.shape==(1,256) for x in inputs)
with torch.inference_mode():
    model(inputs[0],use_cache=True,logits_to_keep=1)
    (out/"ready.json").write_text(json.dumps(dict(pid=os.getpid())))
    while not (out/"go").exists():
        time.sleep(.01)
    time.sleep(.5)
    records=[]
    for index,inp in enumerate(inputs):
        reference=None
        for mode in ("baseline","fixed32"):
            engine.mode=mode
            engine.layer_stats=[]
            calls=engine.pool.calls
            begin=time.monotonic_ns()
            logits=model(inp,use_cache=True,logits_to_keep=1).logits.flatten().float()
            token=int(logits.argmax())
            end=time.monotonic_ns()
            if reference is None:
                reference=logits.clone()
            assert torch.equal(logits,reference), (index,mode,(logits-reference).abs().max().item())
            records.append(dict(prompt=index,mode=mode,begin_ns=begin,end_ns=end,
                first_token=token,dispatches=engine.pool.calls-calls,layers=engine.layer_stats,
                input_ids=inp[0].tolist()))
            time.sleep(.25)
    (out/"records.json").write_text(json.dumps(records,indent=2)+"\n")
    time.sleep(.5)
