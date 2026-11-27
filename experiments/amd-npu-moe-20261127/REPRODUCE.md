# Reproduction

Run these commands from this experiment directory.

## Verify the archived results offline

Python with NumPy and PyTorch suffices for saved-classifier replay. Matplotlib is needed to regenerate figures.

    python scripts/verify_all.py
    python scripts/report.py
    python scripts/plot_results.py
    python scripts/render_readme.py

The first command checks the publication hashes, replays all completed classification cohorts, rechecks the observer binaries and mitigation logits, and validates scheduling logic. These checks use archived data and need no NPU or language-model checkpoint. Verification details are written to VERIFICATION.json.

Individual analyses and plotting commands remain inside each experiment. Their README files describe inputs and outputs. Rendering can vary with plotting-library versions.

## Recollect routing and retrain classifiers

The natural and controlled collectors use the public BF16 model snapshots listed in their metadata. A normal Transformers/Datasets/PyTorch environment with the models cached is required.

    python classification/natural/code/prepare.py
    python classification/natural/code/collect.py granite --gpu 0
    python classification/natural/code/collect.py phi --gpu 1
    python classification/natural/code/classify.py

The frozen prompts and routing records are already included. To reproduce classifier metrics from those routes, use the classification scripts in each cohort. Use a separate checkout or new output copy for acquisition/training, since the original scripts expect their project output layout.

The controlled preparation uses the sibling natural cohort. Its original order is preparation, training/validation collection, calibration, selected-test collection, then evaluation.

    python classification/controlled/code/prepare.py
    python classification/controlled/code/collect.py granite --gpu 0
    python classification/controlled/code/collect.py phi --gpu 1
    python classification/controlled/code/train.py calibrate
    python classification/controlled/code/collect.py granite --gpu 0 --phase test
    python classification/controlled/code/collect.py phi --gpu 1 --phase test
    python classification/controlled/code/train.py evaluate

## Run the AMD mitigation benchmark

Configure the existing Linux XDNA1/XRT/IRON environment as described in runtime/README.md. The environment wrapper accepts GRANITE_MODEL_DIR, PHI_RUNTIME_DIR, LLAMA_CPP_DIR and model/environment locations. Phi is the pinned Q4_K_M GGUF with BF16 expert computation.

    export NPU_WORK_ROOT="$PWD/runs"
    export NPU_RESULTS_ROOT="$NPU_WORK_ROOT/performance"
    mkdir -p "$NPU_WORK_ROOT"
    bash runtime/build_phi.sh
    bash runtime/run_npu.sh python mitigation/code/run_benchmarks.py

The runner waits for existing project classification jobs, then executes each model/mode in an isolated process. Output directories must be new. The timings exclude observer polling.

## Capture a fresh NPU trace

Use existing device access and the same configured environment. The capture scripts create a fresh output directory and retain only the owned workload's PID.

    cc -O2 -Wall -Wextra traces/granite-256/sample_hwctx.c -o "$NPU_WORK_ROOT/sample_hwctx"
    export NPU_SAMPLER="$NPU_WORK_ROOT/sample_hwctx"
    export CAPTURE_DIR="$NPU_WORK_ROOT/granite-256"
    bash runtime/run_npu.sh python traces/granite-256/capture.py

For Phi, build its trace runner separately.

    bash runtime/build_phi.sh "$PWD/traces/phi-256/runner.cpp" "$PWD/traces/phi-256/runner.so"
    export CAPTURE_DIR="$NPU_WORK_ROOT/phi-256"
    bash runtime/run_npu.sh python traces/phi-256/capture.py

The archived capture scripts use fixed prompt lengths and the original public geography text. Workload markers used for validation are saved alongside the observer output. Analysis scripts resolve inputs relative to their own directory; copy an analysis script into a newly captured directory to analyze that capture.

For independent mitigation observation, set a fresh TRACE_OUTPUT and run mitigation/code/capture_trace.py (Granite) or mitigation/code/capture_phi_trace.py (Phi) through runtime/run_npu.sh. NPU_SAMPLER must point to the compiled PID-filtered sampler.
