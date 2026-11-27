#!/usr/bin/env bash
# Configure an existing Linux XDNA1/XRT/IRON environment for these experiments.
set -euo pipefail
RUNTIME_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export AMD_MOE_ROOT="${AMD_MOE_ROOT:-$(cd "$RUNTIME_ROOT/.." && pwd)}"
export QWEN_PERFORMANCE_ROOT="${QWEN_PERFORMANCE_ROOT:-$(cd "$RUNTIME_ROOT/../.." && pwd)/qwen-performance}"
export NPU_VENV="${NPU_VENV:-$HOME/npu-activity-experiment/cnn-venv}"
export XRT_ROOT="${XRT_ROOT:-/opt/xilinx/xrt}"
export GRANITE_MODEL_DIR="${GRANITE_MODEL_DIR:-$AMD_MOE_ROOT/models/granite}"
export PHI_RUNTIME_DIR="${PHI_RUNTIME_DIR:-$AMD_MOE_ROOT/models/phi}"
export PHI_MODEL_FILE="${PHI_MODEL_FILE:-$PHI_RUNTIME_DIR/phi.gguf}"
export LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-$PHI_RUNTIME_DIR/llama}"
export NPU_WORK_ROOT="${NPU_WORK_ROOT:-$PWD}"
export NPU_RUNNER="$RUNTIME_ROOT/run_npu.sh"
export NPU_THREADS="${NPU_THREADS:-4}"
if [[ $# -eq 0 ]]; then
    echo "Usage: bash runtime/run_npu.sh COMMAND [ARGS...]" >&2
    exit 2
fi
if [[ ! -f "$NPU_VENV/bin/activate" || ! -f "$XRT_ROOT/setup.sh" ]]; then
    echo "Set NPU_VENV and XRT_ROOT to an existing configured environment." >&2
    exit 2
fi
source "$NPU_VENV/bin/activate"
source "$XRT_ROOT/setup.sh"
SITE_PACKAGES="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
export MLIR_AIE_INSTALL_DIR="${MLIR_AIE_INSTALL_DIR:-$SITE_PACKAGES/mlir_aie}"
export PEANO_INSTALL_DIR="${PEANO_INSTALL_DIR:-$SITE_PACKAGES/llvm-aie}"
export PATH="$MLIR_AIE_INSTALL_DIR/bin:$PATH"
export LD_LIBRARY_PATH="$MLIR_AIE_INSTALL_DIR/lib:${LD_LIBRARY_PATH:-}"
# Runtime copies supply the exact shared kernel. The optional overlays match
# the configured November 11 installation; an installed environment also works.
OVERLAYS=""
for candidate in "$QWEN_PERFORMANCE_ROOT/python-deps" "$QWEN_PERFORMANCE_ROOT/vendor" "$QWEN_PERFORMANCE_ROOT/code"; do
    if [[ -d "$candidate" ]]; then
        OVERLAYS="$OVERLAYS$candidate:"
    fi
done
export PYTHONPATH="$RUNTIME_ROOT:$MLIR_AIE_INSTALL_DIR/python:$OVERLAYS${PYTHONPATH:-}"
export OMP_NUM_THREADS="$NPU_THREADS" MKL_NUM_THREADS="$NPU_THREADS" OPENBLAS_NUM_THREADS="$NPU_THREADS"
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
exec "$@"
