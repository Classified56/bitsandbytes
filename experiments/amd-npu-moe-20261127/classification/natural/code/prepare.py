"""Freeze a larger natural-question dataset before collecting or classifying."""
from pathlib import Path
import collections
import hashlib
import json
import random
import re
from datasets import load_dataset
from transformers import AutoTokenizer

MODEL_REVISIONS = {
    "ibm-granite/granite-3.1-1b-a400m-instruct": "0da7a48b0276d500ce5922fd2b33944091fc6c09",
    "microsoft/Phi-mini-MoE-instruct": "f620b32c0d3e8f7e76f57ccdaa88e0df8bc8bfcd"
}

root=Path(__file__).resolve().parents[1]
ds=load_dataset("lavita/MedQuAD",split="train")
tokenizers=[AutoTokenizer.from_pretrained(name,revision=MODEL_REVISIONS[name],local_files_only=True)
    for name in ["ibm-granite/granite-3.1-1b-a400m-instruct","microsoft/Phi-mini-MoE-instruct"]]
def normalized(text):
    return re.sub(r"\s+"," ",text).strip().casefold()
groups=collections.defaultdict(list)
seen=set()
duplicates=0
filler=(" Continue the educational discussion by connecting the question to general physiology, "
        "the timing of symptoms, typical observations and the reasons for documenting a clear history. "
        "Organize the explanation with concise paragraphs and distinguish observations from background information.")
for i,r in enumerate(ds):
    focus=(r.get("question_focus") or "").strip()
    question=(r.get("question") or "").strip()
    answer=(r.get("answer") or "").strip()
    if not focus or not question or not answer:
        continue
    key=normalized(question)
    if key in seen:
        duplicates+=1
        continue
    seen.add(key)
    text="Question: "+question+"\nReference information: "+answer
    # Very short answers receive the same neutral continuation text.
    for _ in range(12):
        if all(len(tok.encode(text,add_special_tokens=False))>=256 for tok in tokenizers):
            break
        text+=filler
    ids=[tok.encode(text,add_special_tokens=False)[:256] for tok in tokenizers]
    if not all(len(x)==256 for x in ids):
        continue
    groups[focus].append(dict(source_row=i,question_id=r.get("question_id"),
        document_id=r.get("document_id"),document_url=r.get("document_url"),
        question=question,focus=focus,text=text,token_ids=ids))
ranked=sorted(groups,key=lambda k:(-len(groups[k]),k))
eligible=[k for k in ranked if len(groups[k])>=8]
print("eligible classes with at least 8 unique questions",len(eligible),flush=True)
assert len(eligible)>=100
classes=eligible[:100]
rows=[]
rng=random.Random(20261127)
prefixes=[set(),set()]
for label,focus in enumerate(classes):
    candidates=list(groups[focus])
    rng.shuffle(candidates)
    selected=[]
    for r in candidates:
        if any(tuple(ids) in prefixes[j] for j,ids in enumerate(r["token_ids"])):
            continue
        selected.append(r)
        for j,ids in enumerate(r["token_ids"]):
            prefixes[j].add(tuple(ids))
        if len(selected)==8:
            break
    assert len(selected)==8,(focus,len(selected))
    for within,r in enumerate(selected):
        split="train" if within<4 else ("dev" if within<6 else "test")
        rows.append(dict(id=f'class{label:03d}-row{r["source_row"]}',label=label,
            split=split,class_name=focus,source_row=r["source_row"],question_id=r["question_id"],
            document_id=r["document_id"],document_url=r["document_url"],
            question=r["question"],text=r["text"],
            granite_input_ids=r["token_ids"][0],phi_input_ids=r["token_ids"][1]))
rng.shuffle(rows)
assert len(rows)==800
for field in ["granite_input_ids","phi_input_ids"]:
    assert len({tuple(r[field]) for r in rows})==800
    assert all(len(r[field])==256 for r in rows)
(root/"dataset.json").write_text(json.dumps(rows,indent=2)+"\n")
manifest=dict(source="lavita/MedQuAD",source_rows=len(ds),source_fingerprint=ds._fingerprint,
    classes=100,samples=800,input_tokens=256,split_counts=dict(collections.Counter(r["split"] for r in rows)),
    per_class=dict(train=4,dev=2,test=2),split_seed=20261127,
    split_unit="Unique normalized question; tokenized 256-token prefixes unique for both models",
    selection="100 largest focus classes with at least 8 unique questions, excluding missing question/answer",
    prompts="Natural question plus source answer as reference; neutral continuation only if under 256 tokens",
    duplicate_questions_removed=duplicates,eligible_classes=len(eligible),
    class_names=classes,model_precision="Official BF16 checkpoints, GPU ground truth",
    dataset_sha256=hashlib.sha256((root/"dataset.json").read_bytes()).hexdigest())
(root/"DATASET_MANIFEST.json").write_text(json.dumps(manifest,indent=2)+"\n")
print(json.dumps({k:v for k,v in manifest.items() if k!="class_names"},indent=2))
