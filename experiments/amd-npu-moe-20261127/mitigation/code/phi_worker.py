"""Benchmark the shared expert scheduler inside the existing Phi GGUF runtime.

Run through the configured XRT/IRON environment. Compile phi_runner.cpp against
the existing patched llama.cpp to phi_runner.so alongside this script first.
The baseline and both defenses share the same fused gate/up BF16 arithmetic.
"""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import resource
import time
import traceback


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("baseline", "slots32", "fixed32"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lengths", type=int, nargs="+", default=[51, 256])
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--runner", type=Path, default=Path(__file__).with_name("phi_runner.so"))
    parser.add_argument(
        "--phi-root", type=Path,
        default=Path(os.environ["PHI_RUNTIME_DIR"]))
    parser.add_argument("--prompt-file", type=Path)
    args = parser.parse_args()
    if args.runs < 1 or args.warmups < 0 or args.threads < 1 or min(args.lengths) < 1:
        parser.error("runs, threads and input lengths must be positive; warmups nonnegative")
    return args


def main():
    args = arguments()
    args.output.mkdir(parents=True, exist_ok=False)
    allowed = sorted(os.sched_getaffinity(0))
    if args.threads > len(allowed):
        raise RuntimeError("Insufficient allowed CPUs")
    # On the measured 8700G CPUs 0-7 are one thread per physical core.
    os.sched_setaffinity(0, allowed[:args.threads])
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = str(args.threads)
    os.environ["PHI_PLAIN_WEIGHTS"] = "1"

    import numpy as np
    import torch
    from expert_npu import ExpertNpu

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    engine = ExpertNpu(args.mode)
    lib_path = Path(os.environ["LLAMA_CPP_DIR"]) / "build/bin/libllama.so"
    lib = ct.CDLL(str(lib_path), mode=ct.RTLD_GLOBAL)
    driver = ct.CDLL(str(args.runner.resolve()))
    pointer = ct.c_void_p
    lib.phi_unpack.argtypes = [pointer, ct.c_int, pointer]
    lib.phi_unpack.restype = None

    def tensor_view(address, ctype, shape):
        array = (ctype * int(np.prod(shape))).from_address(address)
        return torch.from_numpy(np.ctypeslib.as_array(array).reshape(shape))

    def unpack(address, expert, rows, columns):
        output = torch.empty((rows, columns), dtype=torch.float32)
        lib.phi_unpack(address, expert, output.data_ptr())
        return output.bfloat16()

    state = {"layer": 0, "layer_input_tokens": [], "calls_before": 0}
    callback_type = ct.CFUNCTYPE(None, ct.c_int, ct.c_int, ct.c_int, *([pointer] * 7))

    @callback_type
    def experts(tokens, hidden, ff, x_ptr, ids_ptr, gates_ptr, gate_w, up_w, down_w, dst):
        try:
            with torch.inference_mode():
                layer = state["layer"]
                state["layer"] += 1
                state["layer_input_tokens"].append(tokens)
                x = tensor_view(x_ptr, ct.c_float, (tokens, hidden)).bfloat16()
                ids = tensor_view(ids_ptr, ct.c_int32, (tokens, 2))
                gates = tensor_view(gates_ptr, ct.c_float, (tokens, 2))
                assignments = [(ids == expert).nonzero() for expert in range(16)]
                sizes = [len(indices) for indices in assignments]
                assert sum(sizes) == 2 * tokens
                grouped = torch.cat([x[indices[:, 0]] for indices in assignments], dim=0)
                weights = []
                for expert in range(16):
                    gate = unpack(gate_w, expert, ff, hidden)
                    up = unpack(up_w, expert, ff, hidden)
                    down = unpack(down_w, expert, hidden, ff)
                    weights.append((torch.cat((gate, up), dim=0), down))
                grouped_output = engine.forward(grouped, sizes, weights)
                assert grouped_output.shape == grouped.shape
                assert grouped_output.dtype == torch.bfloat16
                output = torch.empty((tokens, 2, hidden), dtype=torch.float32)
                start = 0
                for indices, size in zip(assignments, sizes):
                    output[indices[:, 0], indices[:, 1]] = grouped_output[start:start + size].float()
                    start += size
                result = (output * gates.unsqueeze(-1)).sum(dim=1)
                assert torch.isfinite(result).all()
                tensor_view(dst, ct.c_float, (tokens, hidden)).copy_(result)
                if engine.layer_stats:
                    engine.layer_stats[-1].update(layer=layer, input_tokens=tokens)
        except BaseException:
            traceback.print_exc()
            (args.output / "callback-error.txt").write_text(traceback.format_exc())
            os._exit(44)

    lib.phi_set_callback.argtypes = [callback_type]
    lib.phi_set_callback.restype = None
    lib.phi_set_callback(experts)

    request_type = ct.CFUNCTYPE(
        None, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_double,
        ct.c_int, pointer, ct.c_int)
    records = []

    @request_type
    def request(stage, length, index, warmup, elapsed_ms, token, logits_ptr, vocab_size):
        try:
            if stage == 1:
                state["layer"] = 0
                state["layer_input_tokens"] = []
                state["calls_before"] = engine.pool.calls
                state["begin_ns"] = time.monotonic_ns()
                engine.layer_stats = []
                return
            end_ns = time.monotonic_ns()
            assert state["layer"] == 32
            assert state["layer_input_tokens"] == [length] * 31 + [1]
            logits = tensor_view(logits_ptr, ct.c_float, (vocab_size,)).numpy().copy()
            assert np.isfinite(logits).all()
            label = f"len{length}-{'warmup' if warmup else 'run'}{index}"
            np.save(args.output / f"{label}-logits.npy", logits)
            record = dict(
                mode=args.mode, input_tokens=length, repetition=index, warmup=bool(warmup),
                elapsed_ms=elapsed_ms, first_token=token,
                npu_dispatches=engine.pool.calls - state["calls_before"],
                begin_ns=state["begin_ns"], end_ns=end_ns,
                layer_input_tokens=state["layer_input_tokens"],
                layer_stats=engine.layer_stats,
                peak_host_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                logits_file=f"{label}-logits.npy")
            records.append(record)
            with (args.output / "records.jsonl").open("a") as file:
                file.write(json.dumps(record) + "\n")
            print(json.dumps({k: v for k, v in record.items() if k != "layer_stats"}), flush=True)
        except BaseException:
            traceback.print_exc()
            (args.output / "request-error.txt").write_text(traceback.format_exc())
            os._exit(45)

    prompt = args.prompt_file.read_text() if args.prompt_file else (
        "Describe how water moves through a river valley and how the seasons affect the landscape. " * 20)
    length_array = (ct.c_int * len(args.lengths))(*args.lengths)
    driver.phi_benchmark_run.argtypes = [
        ct.c_char_p, ct.c_char_p, ct.POINTER(ct.c_int), ct.c_int,
        ct.c_int, ct.c_int, ct.c_int, request_type]
    driver.phi_benchmark_run.restype = ct.c_int
    configuration = vars(args).copy()
    configuration = {key: str(value) if isinstance(value, Path) else value
                     for key, value in configuration.items()}
    configuration.update(
        model="Phi-mini-MoE Q4_K_M", pid=os.getpid(), cpu_affinity=sorted(os.sched_getaffinity(0)),
        expert_arithmetic="BF16 fused gate/up and down via ExpertNpu",
        torch_version=torch.__version__, final_ffn_positions=1)
    (args.output / "configuration.json").write_text(json.dumps(configuration, indent=2) + "\n")
    rc = driver.phi_benchmark_run(
        os.environ.get("PHI_MODEL_FILE",str(args.phi_root / "phi.gguf")).encode(), prompt.encode(), length_array,
        len(args.lengths), args.warmups, args.runs, args.threads, request)
    if rc:
        raise RuntimeError(f"Phi runner exited with code {rc}")
    assert len(records) == len(args.lengths) * (args.warmups + args.runs)


if __name__ == "__main__":
    main()
