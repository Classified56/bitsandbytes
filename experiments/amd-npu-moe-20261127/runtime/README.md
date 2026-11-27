# Runtime for the AMD experiments

These files configure an existing Linux XDNA1 environment and provide the shared matrix kernel used by the captures. The recorded platform was a Ryzen 7 8700G, Linux kernel 7.0.0-42-generic, XRT 2.21.75, MLIR-AIE 1.4.4, Torch 2.11.0+cpu, and Transformers 4.57.1. All expert matmuls use one AIE compute core.

Installation details and package overlays are retained in the sibling [qwen-performance](../../qwen-performance/README.md) experiment. The wrapper uses that directory by default and accepts an existing configured installation through QWEN_PERFORMANCE_ROOT.

## Paths

Run from the amd-npu-moe-20261127 experiment directory. Set the existing environment and model locations before collecting a new run.

    export NPU_VENV=/path/to/configured-npu-venv
    export XRT_ROOT=/opt/xilinx/xrt
    export QWEN_PERFORMANCE_ROOT=/path/to/configured/qwen-performance-20261111
    export GRANITE_MODEL_DIR=/path/to/granite-checkpoint
    export PHI_RUNTIME_DIR=/path/to/phi-runtime
    export LLAMA_CPP_DIR="$PHI_RUNTIME_DIR/llama"
    export PHI_MODEL_FILE="$PHI_RUNTIME_DIR/phi.gguf"
    export NPU_WORK_ROOT="$PWD/runs"
    mkdir -p "$NPU_WORK_ROOT"

| Variable | Default | Use |
|---|---|---|
| AMD_MOE_ROOT | This experiment directory | Code and artifact root |
| NPU_VENV | $HOME/npu-activity-experiment/cnn-venv | Configured NPU virtual environment |
| XRT_ROOT | /opt/xilinx/xrt | XRT installation |
| QWEN_PERFORMANCE_ROOT | Sibling experiments/qwen-performance | Optional python-deps, vendor, and code overlays |
| GRANITE_MODEL_DIR | $AMD_MOE_ROOT/models/granite | Granite checkpoint |
| PHI_RUNTIME_DIR | $AMD_MOE_ROOT/models/phi | Directory containing phi.gguf and llama/ |
| PHI_MODEL_FILE | $PHI_RUNTIME_DIR/phi.gguf | GGUF path for runners accepting an explicit filename |
| LLAMA_CPP_DIR | $PHI_RUNTIME_DIR/llama | Pinned, patched llama.cpp checkout |
| NPU_WORK_ROOT | Current working directory | Writable acquisition work directory |
| NPU_RUNNER | This run_npu.sh | Environment wrapper used by capture scripts |
| NPU_THREADS | 4 | BLAS/OpenMP thread environment |

run_npu.sh activates the configured environment, sources XRT, adds the exact local shared kernel to PYTHONPATH, and executes the supplied command. Acquisition workers also set CPU affinity and Torch threads. Some original Phi trace runners open phi.gguf relative to their working directory. Their capture scripts must use PHI_RUNTIME_DIR as that directory. New mitigation runners accept an explicit GGUF filename.

Obtain model files separately.

| Model | Source revision |
|---|---|
| ibm-granite/granite-3.1-1b-a400m-instruct | 0da7a48b0276d500ce5922fd2b33944091fc6c09 |
| gabriellarson/Phi-mini-MoE-instruct-GGUF, Phi-mini-MoE-instruct-Q4_K_M.gguf | 2e34b40aac8bb6407b69ab55c55eca4dc5b5f83c |

The recorded Phi GGUF SHA-256 is 4cefb2a4e727322509dac921ee68735ecd4b3546ef28b4366ddab0efdeda1f42. The runtime unpacks GGUF expert matrices into BF16 for the NPU adapter.

## Phi callback library and runners

The Python expert adapters call two exports added to llama.cpp, phi_set_callback and phi_unpack. Use the recorded source commit and build a separate benchmark runner against that library.

    git clone https://github.com/ggml-org/llama.cpp.git "$LLAMA_CPP_DIR"
    git -C "$LLAMA_CPP_DIR" checkout 0e4e925e8fa3d784b39f450050511576a0c8869b
    bash runtime/build_phi.sh

build_phi.sh checks the commit, applies the recorded callback patch, builds libllama, and compiles mitigation/code/phi_runner.cpp to mitigation/code/phi_runner.so. Supply a different runner source and output path for the original Phi capture.

    bash runtime/build_phi.sh "$PWD/traces/phi-256/runner.cpp" "$PWD/traces/phi-256/runner.so"

phi_callback_patch.original.py is the byte-exact acquisition patch. apply_phi_patch.py exposes a configurable source directory with the same patch body. Build dependencies include Git, CMake and a C++ compiler. The wrapper and helper configure or build existing dependencies.

## Example mitigation runs

    bash runtime/run_npu.sh python mitigation/code/granite_worker.py --mode fixed32 --output "$NPU_WORK_ROOT/granite-fixed32"
    bash runtime/run_npu.sh python mitigation/code/phi_worker.py --mode fixed32 --phi-root "$PHI_RUNTIME_DIR" --runner "$PWD/mitigation/code/phi_runner.so" --output "$NPU_WORK_ROOT/phi-fixed32"

Use a new output directory for each acquisition. The baseline and slots32 modes use the same backend and paths. Collection scripts open /dev/accel/accel0 using the existing device permissions. Offline reanalysis uses Python, NumPy and Matplotlib.

## Source record and licenses

linear_backends.py and single_core.py are byte-exact copies of the shared November 11 backend. SOURCE_HASHES.json records their hashes and source locations, plus the original Phi callback patch. Copies retain their original notices. The AMD kernel uses Apache-2.0 WITH LLVM-exception, whose complete text is in MLIR-AIE-LICENSE.txt. The benchmark adapter follows the repository's MIT license. The model and llama.cpp source licenses apply to separately obtained downloads.
