"""Granite prefill benchmark. Run in the existing AMD PyTorch/XRT environment."""
import argparse
import json
import os
import random
import resource
import statistics
import time
from pathlib import Path
from types import MethodType

parser = argparse.ArgumentParser()
parser.add_argument("backend", choices=["cpu", "npu"])
parser.add_argument("threads", type=int, choices=[1, 4])
parser.add_argument("--lengths", type=int, nargs="+", default=[51, 152])
parser.add_argument("--slots", type=int, nargs="+", default=[0, 4])
parser.add_argument("--runs", type=int, default=3)
args = parser.parse_args()
os.sched_setaffinity(0, range(args.threads))
for var in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[var] = str(args.threads)

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

transformers.utils.import_utils._torchvision_available = False
transformers.utils.import_utils._librosa_available = False
torch.set_num_threads(args.threads)
torch.set_num_interop_threads(1)
root = Path.cwd()
model = AutoModelForCausalLM.from_pretrained(os.environ["GRANITE_MODEL_DIR"], dtype=torch.bfloat16,
    attn_implementation="eager", local_files_only=True).eval()
tokenizer = AutoTokenizer.from_pretrained(os.environ["GRANITE_MODEL_DIR"], local_files_only=True)
pool = None
buffers = {}
if args.backend == "npu":
    from linear_backends import NpuPool
    pool = NpuPool(32)

recording = False
markers = []
active_layer = -1
active_expert = -1

def project(x, w):
    if pool is None:
        return torch.nn.functional.linear(x, w)
    # Reuse a device weight buffer for each shape. Weight copying is timed.
    shape = tuple(w.shape)
    if shape not in buffers:
        buffers[shape] = pool.upload(w, False)
    buf = buffers[shape]
    buf.numpy_view().view(np.uint16).reshape(shape)[:] = w.view(torch.uint16).numpy()
    outputs = []
    for block in x.split(32):
        count = len(block)
        padded = torch.nn.functional.pad(block.float(), (0, 0, 0, 32-count))
        start = time.monotonic_ns() if recording else 0
        outputs.append(pool.mm(padded, buf, shape[0], False)[:count].bfloat16())
        if recording:
            markers.append(dict(kind="command",layer=active_layer,expert=active_expert,
                k=shape[1],n=shape[0],rows=count,
                begin_ns=start,end_ns=time.monotonic_ns()))
    return torch.cat(outputs)

def scheduled(layer, x):
    global active_expert
    flat = x.flatten(0, 1)
    _, idx, gates, sizes, logits = layer.router(flat)
    grouped = flat[idx]
    ends = np.cumsum(sizes)
    starts = (ends - sizes).tolist()
    pending = [i for i,s in enumerate(sizes) if s]
    result = torch.empty_like(grouped)
    while pending:
        pos = rng.randrange(len(pending)) if slot else 0
        i = pending[pos]
        start = starts[i]
        stop = min(start+slot, ends[i]) if slot else ends[i]
        active_expert = i
        expert_begin = time.monotonic_ns() if recording else 0
        vals = grouped[start:stop]
        if slot and len(vals) < slot:
            vals = torch.cat((vals, flat[:1].expand(slot-len(vals), -1)))
        a, b = project(vals, layer.input_linear.weight[i]).chunk(2, dim=-1)
        y = project(layer.activation(a)*b, layer.output_linear.weight[i])
        result[start:stop] = y[:stop-start]
        if recording:
            markers.append(dict(kind="expert", layer=active_layer, expert=i, tokens=int(stop-start),
                begin_ns=expert_begin, end_ns=time.monotonic_ns()))
        starts[i] = stop
        if stop == ends[i]:
            pending.pop(pos)
    return torch.zeros_like(flat).index_add_(0, idx, result*gates[:, None]).view_as(x), logits


slot = 0
rng = random.Random(641)
inputs = torch.tensor([tokenizer.encode(
    "Describe how water moves through a river valley and how the seasons affect the landscape. " * 20,
    add_special_tokens=False)[:256]])
for layer in model.model.layers:
    layer.block_sparse_moe.forward = MethodType(scheduled, layer.block_sparse_moe)
def make_pre(index):
    def pre(module, inputs):
        global active_layer
        active_layer = index
        if recording:
            module._begin_ns = time.monotonic_ns()
    return pre

def layer_post(module, inputs, output):
    if recording:
        markers.append(dict(kind="layer",layer=active_layer,
            begin_ns=module._begin_ns,end_ns=time.monotonic_ns()))

for index, layer in enumerate(model.model.layers):
    layer.register_forward_pre_hook(make_pre(index))
    layer.register_forward_hook(layer_post)

capture = Path(os.environ["CAPTURE_DIR"])
assert inputs.shape == (1, 256)
(capture/"input.json").write_text(json.dumps({"input_ids":inputs[0].tolist(),
    "text":tokenizer.decode(inputs[0]),"input_tokens":256}))
with torch.inference_mode():
    model(inputs, use_cache=True, logits_to_keep=1)
    (capture / "ready.json").write_text(json.dumps({"pid": os.getpid(), "warmup_dispatches": pool.calls}))
    while not (capture / "go").exists():
        time.sleep(0.01)
    time.sleep(1)
    recording = True
    calls_before = pool.calls
    begin = time.monotonic_ns()
    out = model(inputs, use_cache=True, logits_to_keep=1).logits.flatten()
    token = out.argmax().item()
    end = time.monotonic_ns()
    recording = False
    (capture/"markers.json").write_text(json.dumps(markers))
    (capture / "prefill.json").write_text(json.dumps({
        "pid": os.getpid(), "begin_ns": begin, "end_ns": end,
        "first_token": token, "dispatches": pool.calls-calls_before,
        "input_tokens": 256, "model": "ibm-granite/granite-3.1-1b-a400m-instruct",
        "slot": 0, "host_threads": 4, "clock": "CLOCK_MONOTONIC"}, indent=2))
    time.sleep(1)
