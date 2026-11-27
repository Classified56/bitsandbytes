#!/usr/bin/env bash
# Build the recorded Phi callback library and one chosen benchmark runner.
set -euo pipefail
RUNTIME_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AMD_MOE_ROOT="${AMD_MOE_ROOT:-$(cd "$RUNTIME_ROOT/.." && pwd)}"
PHI_RUNTIME_DIR="${PHI_RUNTIME_DIR:-$AMD_MOE_ROOT/models/phi}"
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-$PHI_RUNTIME_DIR/llama}"
PINNED_COMMIT=0e4e925e8fa3d784b39f450050511576a0c8869b
RUNNER_SOURCE="${1:-$AMD_MOE_ROOT/mitigation/code/phi_runner.cpp}"
RUNNER_OUTPUT="${2:-${RUNNER_SOURCE%.cpp}.so}"
if [[ ! -d "$LLAMA_CPP_DIR/.git" || ! -f "$RUNNER_SOURCE" ]]; then
    echo "Set LLAMA_CPP_DIR to the pinned checkout and pass an existing runner.cpp." >&2
    exit 2
fi
ACTUAL_COMMIT="$(git -C "$LLAMA_CPP_DIR" rev-parse HEAD)"
if [[ "$ACTUAL_COMMIT" != "$PINNED_COMMIT" ]]; then
    echo "Expected llama.cpp commit $PINNED_COMMIT; found $ACTUAL_COMMIT." >&2
    exit 2
fi
python3 "$RUNTIME_ROOT/apply_phi_patch.py" --llama-dir "$LLAMA_CPP_DIR"
cmake -S "$LLAMA_CPP_DIR" -B "$LLAMA_CPP_DIR/build"     -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=ON     -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF
cmake --build "$LLAMA_CPP_DIR/build" -j "${BUILD_JOBS:-4}" --target llama-simple
g++ -O2 -shared -fPIC "$RUNNER_SOURCE"     -I"$LLAMA_CPP_DIR/include" -I"$LLAMA_CPP_DIR/ggml/include"     -L"$LLAMA_CPP_DIR/build/bin" -lllama     "-Wl,-rpath,$LLAMA_CPP_DIR/build/bin" -o "$RUNNER_OUTPUT"
echo "Built $RUNNER_OUTPUT"
