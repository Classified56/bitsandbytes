Natural MedQuAD ground-truth classification with more classes

The primary experiment uses 100 medical focus classes, 800 natural question and
reference-answer prompts, and exactly 256 input tokens for each model.
There are four training, two validation and two test questions per class.
No normalized question or exact tokenized 256-token input prefix crosses splits.
The random split and acquisition order are frozen with seed 20261127.

Source:
https://huggingface.co/datasets/lavita/MedQuAD
https://github.com/abachaa/MedQuAD
The downloaded snapshot has 47,441 rows and dataset fingerprint b0b6974e38e739de.
The source is educational medical questions and answers, without patient records.
Selection uses available source questions, not classification outcomes.
Missing questions/answers and duplicate normalized questions are removed.
100 of the 114 eligible focus classes with at least eight independent questions
are selected by descending available question count, with lexical tie-breaking.
Eight questions per class are selected, then assigned 4/2/2 to train/dev/test.
A prompt is the natural question followed by its source answer as reference.
When under 256 tokens, the same neutral educational continuation is appended.
Both models' tokenized prefixes are checked for uniqueness before collection.

The initially proposed 24 independent questions per class were unavailable.
Deduplicated MedQuAD provides at most 11 independent question strings per focus.
The reduction to eight per class was made before any routing collection or
classification, based solely on source availability.

Models and runtime:
- ibm-granite/granite-3.1-1b-a400m-instruct, BF16,
  revision 0da7a48b0276d500ce5922fd2b33944091fc6c09.
- microsoft/Phi-mini-MoE-instruct, BF16,
  revision f620b32c0d3e8f7e76f57ccdaa88e0df8bc8bfcd.
Routing collection ran on nimrod using two NVIDIA RTX PRO 6000 Blackwell Server
Edition GPUs, one per model. Transformers 4.57.1, PyTorch 2.11.0+cu130,
batch size one, eager attention, no KV reuse, final-position logits only.
Every layer processes all 256 positions. Actual router outputs used in forward
execution provide the load features. No AMD NPU runtime or traces are used.

Phi differs from the earlier eight-class pilot, which used native Q4_K_M
llama.cpp and pruned the final FFN to one output position. This experiment uses
the official full BF16 checkpoint and processes all positions in every FFN.
Consequently, changes from that earlier pilot cannot be attributed only to
dataset complexity or class count.

Feature comparison:
1. Exact token counts for each layer/expert, flattened.
2. Ideal counts for the previously tested 32-row NPU implementation:
   Granite = 2*ceil(tokens/32); Phi = 3*ceil(tokens/32).
Both features use the same routing record and split. They measure information
lost from load quantization, with perfect expert identity and boundaries.
There is no counter noise or autonomous trace segmentation.

Classifier:
The preceding pilot's settings are retained: Linear(input,64), ReLU,
Linear(64,number_of_classes), AdamW, learning rate 0.001, weight decay 0.01,
300 epochs, and seeds 0-4. Standardization uses training statistics.
The checkpoint minimizing validation cross entropy is selected. Test samples
are not used for selection. Standard deviations describe initialization variation
on a single fixed split and do not quantify dataset uncertainty.
Per-class training is limited to four independent questions. Low test accuracy
can therefore reflect data scarcity as well as natural variability and class count.

Class-count diagnostics:
After observing the primary 100-class results, nested 20/50-class diagnostics
were added. Their classes are prefixes of a seeded random permutation of the
100 fixed classes. All prior routes, split memberships and classifier settings
are retained. Labels are renumbered, without selecting samples by performance.
All results are retained and the diagnostic timing is recorded in each manifest.

Contents:
FINAL_RESULTS.txt: combined concise tables.
COMPARISON.json: aggregate metrics for all cohorts.
classification_by_classes.png: class-count comparison.
dataset.json: frozen primary prompts, source identifiers, split and both tokenizations.
DATASET_MANIFEST.json: source fingerprint, class list, split and dataset hash.
ground-truth/: original router observations, model metadata, per-seed results,
  predictions, fitted classifiers, verification and primary figures.
subsets/20 and subsets/50: explicitly derived diagnostic data/results.
code/prepare.py: source selection, de-duplication, tokenization and split.
code/collect.py: actual GPU routing capture for each model.
code/classify.py: paired feature verification and classifier training.
code/make_subsets.py: deterministic nested class subsets.
code/verify.py: replay classifiers, verify all test predictions and source features.
code/report.py: regenerate combined results and the class-count figure.

Reproduction:
Use a standard Transformers/Datasets/PyTorch environment with access to the
specified public model snapshots. Run code/prepare.py, then code/collect.py
granite --gpu 0 and code/collect.py phi --gpu 1. With routes present, run
code/classify.py followed by code/verify.py. The nested diagnostic pipeline is
code/make_subsets.py, then code/classify.py and code/verify.py with
--root subsets/20 and --root subsets/50. Run code/report.py for the final table.
Source paths are relative to this project directory.
