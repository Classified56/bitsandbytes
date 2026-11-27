"""Pure CPU Granite routing ground truth, without NPU runtime imports."""
import os
from pathlib import Path
import json
import time
os.sched_setaffinity(0,[0,1,2,3])
import torch
import transformers
transformers.utils.import_utils._torchvision_available=False
transformers.utils.import_utils._librosa_available=False
from transformers import AutoModelForCausalLM,AutoTokenizer
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
root=Path(__file__).resolve().parents[1]
out=root/"ground-truth"
out.mkdir(exist_ok=True)
checkpoint=os.environ.get("GRANITE_MODEL_DIR","ibm-granite/granite-3.1-1b-a400m-instruct")
model=AutoModelForCausalLM.from_pretrained(checkpoint,dtype=torch.bfloat16,attn_implementation="eager",local_files_only=True).eval()
tok=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
counts={}
def hook(index):
    def save(module,inputs,outputs):
        assert index not in counts
        counts[index]=outputs[3]
    return save
for i,layer in enumerate(model.model.layers):
    layer.block_sparse_moe.router.register_forward_hook(hook(i))
dataset=json.loads((root/"dataset.json").read_text())
with torch.inference_mode(),(out/"granite.jsonl").open("x") as file:
    for i,item in enumerate(dataset):
        counts={}
        ids=tok.encode(item["text"],add_special_tokens=False)[:256]
        assert len(ids)==256
        begin=time.monotonic()
        result=model(torch.tensor([ids]),use_cache=True,logits_to_keep=1)
        features=[counts[j] for j in range(24)]
        assert all(len(c)==32 and sum(c)==256*8 for c in features)
        file.write(json.dumps(dict(id=item["id"],sample_index=i,counts=features,input_ids=ids,
            first_token=result.logits[0,-1].argmax().item()))+"\n")
        file.flush()
        print(i+1,len(dataset),round(time.monotonic()-begin,3),flush=True)
