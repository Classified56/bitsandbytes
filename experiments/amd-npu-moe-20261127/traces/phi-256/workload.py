"""Run the Phi prefill benchmark inside the measured process."""
import argparse
import ctypes as ct
import os
import random
import traceback
import json
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("mode", choices=["native", "cpu", "npu"])
parser.add_argument("threads", type=int, choices=[1,4])
parser.add_argument("slot", type=int, choices=[0,4])
args = parser.parse_args()
os.sched_setaffinity(0, range(args.threads))
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = str(args.threads)
root = Path(os.environ["PHI_RUNTIME_DIR"])
lib = ct.CDLL(str(Path(os.environ["LLAMA_CPP_DIR"]) / "build/bin/libllama.so"), mode=ct.RTLD_GLOBAL)
capture = Path(os.environ["CAPTURE_DIR"])
driver = ct.CDLL(str(Path(__file__).with_name("runner.so")))
if args.mode != "native":
    os.environ["PHI_PLAIN_WEIGHTS"] = "1"
    import numpy as np
    import torch
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    pool = None
    scratch = {}
    if args.mode == "npu":
        from linear_backends import NpuPool
        pool = NpuPool(32)
    rng = random.Random(641)
    addr = ct.c_void_p
    lib.phi_unpack.argtypes = [addr,ct.c_int,addr]
    lib.phi_unpack.restype = None

    def unpack(raw, expert, n, k):
        w = torch.empty((n,k), dtype=torch.float32)
        lib.phi_unpack(raw,expert,w.data_ptr())
        return w.bfloat16()

    recording = False
    markers = []
    active_layer = -1
    active_expert = -1
    active_projection = ""

    def matmul(x, w):
        if pool is None:
            return torch.nn.functional.linear(x,w)
        key = tuple(w.shape)
        if key not in scratch:
            scratch[key] = pool.upload(w,False)
        buf = scratch[key]
        buf.numpy_view().view(np.uint16).reshape(key)[:] = w.view(torch.uint16).numpy()
        parts = []
        for rows in x.split(32):
            padded = torch.nn.functional.pad(rows.float(),(0,0,0,32-len(rows)))
            start = time.monotonic_ns() if recording else 0
            parts.append(pool.mm(padded,buf,key[0],False)[:len(rows)].bfloat16())
            if recording:
                markers.append(dict(kind="command",layer=active_layer,expert=active_expert,
                    projection=active_projection,rows=len(rows),k=key[1],n=key[0],
                    begin_ns=start,end_ns=time.monotonic_ns()))
        return torch.cat(parts)

    def view(ptr, ctype, shape):
        data = (ctype * int(np.prod(shape))).from_address(ptr)
        return torch.from_numpy(np.ctypeslib.as_array(data).reshape(shape))

    callback_type = ct.CFUNCTYPE(None,ct.c_int,ct.c_int,ct.c_int,*([addr]*7))
    @callback_type
    def experts(tokens, hidden, ff, xptr, idptr, gateptr, w1, w2, w3, dst):
        global active_layer, active_expert, active_projection
        if recording:
            active_layer += 1
        try:
            x = view(xptr,ct.c_float,(tokens,hidden)).bfloat16()
            ids = view(idptr,ct.c_int32,(tokens,2))
            gates = view(gateptr,ct.c_float,(tokens,2))
            output = torch.empty((tokens,2,hidden))
            queues = {}
            matrices = {}
            for i in range(16):
                indices = (ids == i).nonzero()
                if len(indices):
                    queues[i] = list(indices.split(args.slot)) if args.slot else [indices]
                    matrices[i] = (unpack(w1,i,ff,hidden),unpack(w2,i,ff,hidden),unpack(w3,i,hidden,ff))
            while queues:
                i = rng.choice(list(queues)) if args.slot else next(iter(queues))
                assigned = queues[i].pop(0)
                if not queues[i]:
                    del queues[i]
                active_expert = i
                expert_start = time.monotonic_ns() if recording else 0
                rows, ranks = assigned.T
                vals = x[rows]
                if len(vals)<args.slot:
                    vals = torch.cat((vals,x[:1].expand(args.slot-len(vals),-1)))
                a,b,c = matrices[i]
                active_projection = "gate"
                gate_out = matmul(vals,a)
                active_projection = "up"
                up_out = matmul(vals,b)
                z = torch.nn.functional.silu(gate_out)*up_out
                active_projection = "down"
                output[rows,ranks] = matmul(z,c)[:len(rows)].float()
                if recording:
                    markers.append(dict(kind="expert",layer=active_layer,expert=i,
                        tokens=len(rows),begin_ns=expert_start,end_ns=time.monotonic_ns()))
            view(dst,ct.c_float,(tokens,hidden)).copy_((output*gates.unsqueeze(-1)).sum(1))
        except BaseException:
            traceback.print_exc()
            os._exit(44)
    lib.phi_set_callback.argtypes = [callback_type]
    lib.phi_set_callback(experts)
stage_type = ct.CFUNCTYPE(None,ct.c_int)
@stage_type
def stage(which):
    global recording, active_layer, begin, calls_before
    if which == 1:
        (capture/"ready.json").write_text(json.dumps({"pid":os.getpid(),"warmup_dispatches":pool.calls}))
        while not (capture/"go").exists():
            time.sleep(.01)
        time.sleep(1)
        active_layer = -1
        calls_before = pool.calls
        recording = True
        begin = time.monotonic_ns()
    else:
        end = time.monotonic_ns()
        recording = False
        (capture/"markers.json").write_text(json.dumps(markers))
        (capture/"prefill.json").write_text(json.dumps(dict(pid=os.getpid(),
            begin_ns=begin,end_ns=end,dispatches=pool.calls-calls_before,
            input_tokens=256,model="Phi-mini-MoE Q4_K_M",slot=0,host_threads=4)))
        time.sleep(1)
driver.phi_set_stage_callback.argtypes = [stage_type]
driver.phi_set_stage_callback(stage)
rc = driver.phi_run(args.threads,1)
if args.mode == "npu":
    print("OWN_NPU_DISPATCHES",pool.calls,flush=True)
    assert pool.calls>0
raise SystemExit(rc)
