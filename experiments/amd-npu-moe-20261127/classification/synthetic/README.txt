Ground-truth comparison of exact expert loads and ideal kernel counts

The user requested a pure ground-truth experiment. The final experiment uses
CPU inference only and does not require an AMD NPU runtime. It classifies eight
locally authored fictional medical topics using the same train/dev/test splits
for two feature representations and for both models.

dataset.json contains 160 unique prompts. prompts.txt preserves acquisition order.
There are 20 prompt templates, each instantiated once per medical topic.
Templates 0-11 are training, 12-15 validation, and 16-19 testing. Repeated template
identities do not cross splits. Prompts include public textbook-style condition
descriptions and neutral educational instructions. No real patient data is used.
Each model truncates its own tokenized input to exactly 256 tokens.
Token ID duplicates across samples are checked before classifier training.
This is a small synthetic topic-classification pilot, with four test samples
per class. It does not assess clinical diagnosis or unrestricted prompt recovery.

Granite:
IBM Granite-3.1-1B-A400M-Instruct,
revision 0da7a48b0276d500ce5922fd2b33944091fc6c09.
Native Transformers BF16 CPU inference. A hook records the actual router
expert_size output for all 24 layers. Each row sums to 256*8 assignments.
No matmul replacement or NPU module is loaded.

Phi:
Phi-mini-MoE-instruct-Q4_K_M.gguf,
GGUF repository revision 2e34b40aac8bb6407b69ab55c55eca4dc5b5f83c.
File SHA256 4cefb2a4e727322509dac921ee68735ecd4b3546ef28b4366ddab0efdeda1f42.
Native llama.cpp CPU inference. An evaluation callback observes the actual
selected-expert index tensor and counts assignments for all 32 layers.
The modified expert callback used in previous NPU tests remains disabled.
llama.cpp commit 0e4e925e8fa3d784b39f450050511576a0c8869b.
Layers 0-30 each sum to 256*2 assignments. llama.cpp computes only the selected
final output position before the last FFN, whose assignments sum to 2.
Phi native Q4_K_M inference differs from the earlier experimental hybrid that
converted expert weights to BF16 and ran their matmuls on XDNA1.

Features:
(1) Flattened per-layer per-expert exact token counts.
(2) Ideal total kernels per expert, computed as 2*ceil(load/32) for Granite
and 3*ceil(load/32) for Phi, from the measured native routing ground truth.
The count formulas are specific to the previously tested 32-row kernels.
This experiment measures the information retained after load quantization.
It contains no actual counter observations, sampling noise or autonomous expert
segmentation/identification.

Classification:
See PROTOCOL.json for the fixed training settings.
The MLP is Linear(input,64), ReLU, Linear(64,8). Normalization uses training
statistics only. AdamW trains for 300 epochs with learning rate 0.001 and
weight decay 0.01. The checkpoint with lowest validation cross entropy is
selected. Five random training seeds are evaluated on the same held-out test.
The reported seed standard deviation does not quantify dataset uncertainty.

Files:
ground-truth/granite.jsonl and phi.jsonl: original CPU route records and inputs.
ground-truth/*-features.npz: paired feature arrays and fixed split indices.
ground-truth/classification.json: per-seed metrics and confusion matrices.
ground-truth/test_predictions.csv: every held-out prediction.
ground-truth/FINAL_RESULTS.txt: concise classification table.
ground-truth/classification.png: comparison figure.
ground-truth/*.pt: trained small classifiers and training normalization.
code/make_dataset.py: recreate synthetic prompts and split manifest.
code/granite_gt.py: native CPU Granite routing acquisition.
code/phi_gt.cpp: native CPU Phi routing acquisition.
code/classify_gt.py: verify routes and train paired feature classifiers.
code/plot_gt.py: reproduce the figure.

Run data generation from the project root. Run Granite using a normal
Transformers/PyTorch environment with the checkpoint path in granite_gt.py.
Compile phi_gt.cpp against the pinned llama.cpp checkout and run with
three arguments: checkpoint.gguf prompts.txt output.jsonl.
With both route files present, run code/classify_gt.py and code/plot_gt.py.
The classifier requires NumPy and PyTorch, and the figure requires Matplotlib.

The cancelled initial NPU collection is recorded in the publication provenance
omission list. Its unused scripts and partial data are excluded from the results.
