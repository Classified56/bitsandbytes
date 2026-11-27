# Sources and licenses

## MedQuAD

The natural and controlled classification datasets derive from MedQuAD by Asma Ben Abacha and Dina Demner-Fushman.

- Original dataset and attribution details: https://github.com/abachaa/MedQuAD
- Source license, CC BY 4.0: https://github.com/abachaa/MedQuAD/blob/master/LICENSE.txt
- Downloaded dataset mirror: https://huggingface.co/datasets/lavita/MedQuAD

The upstream license and readme are retained in third_party/. Source question/document identifiers and URLs remain in the frozen prompts. Modifications include filtering missing records, question deduplication, selecting focus classes, fixing split membership, adding educational continuation, and tokenizing/truncating model inputs. The controlled candidates additionally use authored templates and limited reference excerpts. The selected controlled task uses topic names and authored instructions with zero reference-answer words. The manifests and protocols record these transformations.

The eight-class synthetic prompts were authored for this experiment. No patient records were used.

## NPU monitor and kernels

The context sampler derives from https://github.com/xth7z/xdna-npu-activity at commit 7b2461c6758ea28757b69aa9668531a4717baf04, under MIT. It was adapted to filter recorded contexts by the owned workload PID.

The shared backend and AMD single-core kernel match the November 11 qwen-performance experiment in this repository. runtime/SOURCE_HASHES.json records their exact hashes. The kernel retains its Apache-2.0 WITH LLVM-exception notices, with the full license in runtime/MLIR-AIE-LICENSE.txt.

The Phi callback adapter uses the separately obtained MIT-licensed llama.cpp source at commit 0e4e925e8fa3d784b39f450050511576a0c8869b.

The language-model weights are separately obtained under their upstream terms. This folder contains observations, code and small classifier checkpoints.
