Validation-calibrated medical prompt classification

Purpose
Construct a controlled medical topic task whose exact-load classifier performs
near 90% on validation, then evaluate exact loads and ideal 32-token kernel
counts on a previously uncollected test split. This is a controlled templated
task derived from MedQuAD topic names, distinct from the earlier natural QA task.

Data construction
100 topic labels and reference-answer sources come from the frozen cohort in
../natural. There are 20 authored instruction templates
per topic, plus varied neutral educational continuation paragraphs.
Templates 0-11 form training, 12-15 validation, and 16-19 testing.
A reference source is drawn from the corresponding earlier source-question
split. The template IDs and source-question membership do not cross splits.
No exact tokenized 256-token prefix is duplicated within a candidate task.
Every input is truncated to exactly 256 tokens with each model's tokenizer.
This increases controlled prompt coverage, not the number of independent source
MedQuAD questions.

Predefined calibration candidates
Reference-answer budgets: 0, 16 or 64 words.
Class counts: 32, 64 or 100, using nested prefixes of a seeded class permutation.
There are nine configurations shared by both models.
Only exact expert-load validation accuracy is used for task calibration.
The objective is the mean absolute distance from 90% across both models,
averaged over classifier seeds 0,1,2.
Ties prefer more classes, then more reference words.
The entire calibration grid is retained in calibration.json.
No ideal-kernel validation/test outcome is used to select the task.

Selection
32 classes and reference budget zero were selected.
Therefore selected prompts consist of a medical topic instruction and neutral
continuation. They contain no source answer excerpt.
The selected dataset has 640 prompts: 384 train, 128 validation and 128 test,
or 12/4/4 per class. Chance accuracy is 3.125%.
The validation exact-load means used in selection were 90.365% for Granite and
88.542% for Phi. selection.json was frozen before test routing acquisition.
Only the chosen 32-class, budget-zero test routes were then collected.
The held-out test distribution differs from the calibration templates, so
test accuracy is not constrained to be 90%.

Runtime and routing
Nimrod GPUs ran official BF16 Granite-3.1-1B-A400M-Instruct and
Phi-mini-MoE-instruct. Model revisions and software are in ground-truth/.
Batch size one, eager attention, 256 positions through every MoE layer,
no KV reuse. Actual router outputs used by inference provide load counts.
No AMD NPU runtime or counter trace is used.
The ideal kernel representation is 2*ceil(load/32) for Granite and
3*ceil(load/32) for Phi. Expert identity and attribution are assumed known.

Classification
Linear(input,64), ReLU, Linear(64,classes).
AdamW, learning rate 0.001, weight decay 0.01, 300 epochs.
Training-set mean and standard deviation normalize every feature.
The epoch with minimum validation cross entropy is retained.
Final results use seeds 0-4 for both feature types.
The already trained exact-feature seed 0-2 checkpoints are reused after selection,
and only seeds 3-4 are added. All held-out results are retained.
The theoretical-kernel classifiers are trained after configuration selection.
The reported standard deviation describes training-seed variation on the same
128 test prompts, not population uncertainty.

Independent verification
verify.py replays the validation objective, checks that no test routing record
was present in calibration, validates disjoint template/source memberships,
and reproduces all 2560 test predictions from 20 saved classifiers.
All raw observations, prompts, input IDs, calibration trials and predictions
are available. Prior eight-class and natural MedQuAD results remain separate.

Files
FINAL_RESULTS.txt: selected-task results and full validation grid.
selected_dataset.json: the chosen 640 prompts and their tokenizer IDs.
selection.json: frozen validation-only task choice.
calibration.json: all 18 model/configuration validation summaries.
results.json: per-model, per-feature, per-seed held-out metrics.
test_predictions.json: all held-out predictions.
comparison.json and classification.png: result table and visualization.
verification.json: replay checks.
budget*/dataset.json: all candidate input prompts.
budget*/ground-truth/*-calibration.jsonl: training/validation routing records.
budget0/ground-truth/*-test.jsonl: selected held-out routing records only.
classifiers/: fitted classifier weights and normalization.
code/: dataset preparation, routing acquisition, calibration, evaluation and report.
PROTOCOL.json: recorded candidate list and selection rule.
class_order.json and templates.json: deterministic task definitions.

Reproduction
Run code/prepare.py with the prior frozen MedQuAD cohort alongside this folder.
It requires standard Transformers tokenizers for the two public model checkpoints.
Run code/collect.py granite --gpu 0 and code/collect.py phi --gpu 1.
Then run code/train.py calibrate to select a shared configuration using validation.
With selection.json present, run the two collectors again with --phase test.
Run code/train.py evaluate, code/verify.py and code/report.py.
A normal Transformers/PyTorch GPU environment and local NumPy/PyTorch/Matplotlib
environment suffice. No XDNA hardware is required.
