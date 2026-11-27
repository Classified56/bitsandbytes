"""Matched baseline and defensive Granite scheduler on the AMD XDNA1 backend."""
import argparse
import json
import os
import time
from pathlib import Path
from types import MethodType

p=argparse.ArgumentParser()
p.add_argument("--mode",choices=["baseline","slots32","fixed32"],required=True)
p.add_argument("--output",type=Path,required=True)
p.add_argument("--lengths",type=int,nargs="+",default=[51,256])
p.add_argument("--runs",type=int,default=3)
p.add_argument("--warmups",type=int,default=1)
p.add_argument("--threads",type=int,default=4)
args=p.parse_args()
os.sched_setaffinity(0,range(args.threads))
for var in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[var]=str(args.threads)
import numpy as np
import torch
import transformers
transformers.utils.import_utils._torchvision_available=False
transformers.utils.import_utils._librosa_available=False
from transformers import AutoModelForCausalLM,AutoTokenizer
from expert_npu import ExpertNpu
torch.set_num_threads(args.threads)
torch.set_num_interop_threads(1)
checkpoint=Path(os.environ.get("GRANITE_MODEL_DIR","ibm-granite/granite-3.1-1b-a400m-instruct"))
model=AutoModelForCausalLM.from_pretrained(checkpoint,dtype=torch.bfloat16,
    attn_implementation="eager",local_files_only=True).eval()
tokenizer=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
engine=ExpertNpu(args.mode)
args.output.mkdir(parents=True,exist_ok=True)

def forward(layer,x):
    flat=x.flatten(0,1)
    _,indices,gates,sizes,logits=layer.router(flat)
    grouped=flat[indices]
    weights=[(layer.input_linear.weight[i],layer.output_linear.weight[i])
             for i in range(len(sizes))]
    out=engine.forward(grouped,sizes,weights)
    result=torch.zeros_like(flat).index_add_(0,indices,out*gates[:,None])
    return result.view_as(x),logits

layers=[layer.block_sparse_moe for layer in model.model.layers]
text="Describe how water moves through a river valley and how the seasons affect the landscape. "*20
ids=tokenizer.encode(text,add_special_tokens=False)
reports=[]
with torch.inference_mode():
    references={}
    for length in args.lengths:
        reference=model(torch.tensor([ids[:length]]),use_cache=True,logits_to_keep=1).logits.flatten().float()
        references[length]=reference
    for layer in layers:
        layer.forward=MethodType(forward,layer)
    for length in args.lengths:
        inputs=torch.tensor([ids[:length]])
        assert inputs.shape==(1,length)
        measured=[]
        for repeat in range(args.warmups+args.runs):
            engine.layer_stats=[]
            calls_before=engine.pool.calls
            begin=time.monotonic_ns()
            logits=model(inputs,use_cache=True,logits_to_keep=1).logits.flatten().float()
            token=logits.argmax().item()
            end=time.monotonic_ns()
            assert len(engine.layer_stats)==24
            assert all(r["assignments"]==length*8 for r in engine.layer_stats)
            record=dict(mode=args.mode,length=length,repeat=repeat,
                warmup=repeat<args.warmups,begin_ns=begin,end_ns=end,latency_ms=(end-begin)/1e6,
                first_token=token,reference_token=references[length].argmax().item(),
                max_logit_error=(logits-references[length]).abs().max().item(),
                npu_commands=engine.pool.calls-calls_before,layers=engine.layer_stats)
            np.save(args.output/f"logits-{length}-{repeat}.npy",logits.numpy())
            print(json.dumps(record),flush=True)
            reports.append(record)
(args.output/"records.json").write_text(json.dumps(reports,indent=2)+"\n")
