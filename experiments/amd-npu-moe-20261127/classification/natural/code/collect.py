"""Collect actual per-prompt routing on an official BF16 model; no NPU."""
import argparse
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM

MODEL_REVISIONS = {
    "ibm-granite/granite-3.1-1b-a400m-instruct": "0da7a48b0276d500ce5922fd2b33944091fc6c09",
    "microsoft/Phi-mini-MoE-instruct": "f620b32c0d3e8f7e76f57ccdaa88e0df8bc8bfcd"
}

p=argparse.ArgumentParser()
p.add_argument("model",choices=["granite","phi"])
p.add_argument("--gpu",type=int,required=True)
a=p.parse_args()
torch.set_num_threads(8)
torch.set_num_interop_threads(1)
torch.manual_seed(0)
root=Path(__file__).resolve().parents[1]
out=root/"ground-truth"
out.mkdir(exist_ok=True)
name={"granite":"ibm-granite/granite-3.1-1b-a400m-instruct","phi":"microsoft/Phi-mini-MoE-instruct"}[a.model]
device=f"cuda:{a.gpu}"
model=AutoModelForCausalLM.from_pretrained(name,revision=MODEL_REVISIONS[name],dtype=torch.bfloat16,
    local_files_only=True,attn_implementation="eager").to(device).eval()
layers,experts,k=model.config.num_hidden_layers,model.config.num_local_experts,model.config.num_experts_per_tok
counts={}
if a.model=="granite":
    def hook(index):
        def save(module,inputs,outputs):
            assert index not in counts
            sizes=outputs[3]
            counts[index]=sizes.detach().cpu().tolist() if torch.is_tensor(sizes) else list(sizes)
        return save
    for index,layer in enumerate(model.model.layers):
        layer.block_sparse_moe.router.register_forward_hook(hook(index))
else:
    from transformers.models.phimoe import modeling_phimoe as backend
    original=backend.sparsemixer
    active_layer=-1
    def prehook(index):
        def set_index(module,inputs):
            global active_layer
            active_layer=index
        return set_index
    for index,layer in enumerate(model.model.layers):
        layer.block_sparse_moe.register_forward_pre_hook(prehook(index))
    def save_selected(*args,**kwargs):
        result=original(*args,**kwargs)
        assert active_layer not in counts
        counts[active_layer]=torch.bincount(result[1].flatten(),minlength=experts).cpu().tolist()
        return result
    backend.sparsemixer=save_selected
meta=dict(model=name,revision=getattr(model.config,"_commit_hash",None),
    model_type=model.config.model_type,layers=layers,experts=experts,top_k=k,
    dtype="bfloat16",batch_size=1,input_tokens=256,device=torch.cuda.get_device_name(a.gpu),
    torch=torch.__version__,transformers=transformers.__version__,
    router_observation="Actual router outputs used in the model forward",
    attention="eager",use_cache=False,logits_to_keep=1)
(out/f"{a.model}-metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
print(json.dumps(meta),flush=True)
data=json.loads((root/"dataset.json").read_text())
with torch.inference_mode(),(out/f"{a.model}.jsonl").open("x") as file:
    start=time.monotonic()
    for index,item in enumerate(data):
        ids=item[f"{a.model}_input_ids"]
        assert len(ids)==256
        counts={}
        result=model(torch.tensor([ids],device=device),use_cache=False,logits_to_keep=1)
        values=np.array([counts[j] for j in range(layers)],dtype=np.int32)
        assert values.shape==(layers,experts) and np.all(values.sum(axis=1)==256*k)
        record=dict(sample_index=index,id=item["id"],counts=values.tolist(),
            first_token=result.logits[0,-1].argmax().item())
        file.write(json.dumps(record)+"\n");file.flush()
        if index%10==0 or index==len(data)-1:
            print(json.dumps(dict(completed=index+1,total=len(data),elapsed_s=time.monotonic()-start)),flush=True)
