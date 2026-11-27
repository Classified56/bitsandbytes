"""Freeze template/source-disjoint candidate tasks for validation calibration."""
from pathlib import Path
import hashlib
import json
import random
from transformers import AutoTokenizer
MODEL_REVISIONS = {
    "ibm-granite/granite-3.1-1b-a400m-instruct": "0da7a48b0276d500ce5922fd2b33944091fc6c09",
    "microsoft/Phi-mini-MoE-instruct": "f620b32c0d3e8f7e76f57ccdaa88e0df8bc8bfcd"
}

root=Path(__file__).resolve().parents[1]
source=json.loads((root.parent/"natural/dataset.json").read_text())
templates=json.loads((root/"templates.json").read_text())
tokenizers={name:AutoTokenizer.from_pretrained(repo,revision=MODEL_REVISIONS[repo],local_files_only=True)
    for name,repo in [("granite","ibm-granite/granite-3.1-1b-a400m-instruct"),
                      ("phi","microsoft/Phi-mini-MoE-instruct")]}
groups={}
for row in source:
    groups.setdefault((row["label"],row["split"]),[]).append(row)
neutral=[
"Organize the educational discussion into background, observations and terminology. Explain how ideas relate to one another without assuming prior specialist knowledge.",
"Use a clear progression from basic definitions to general mechanisms. Include the importance of documenting time, context and changes in reported observations.",
"Write complete sentences suitable for a classroom discussion. Identify the concepts that a learner should understand before moving to a detailed case.",
"Explain the vocabulary in plain language and connect it with general physiology. The purpose is to support understanding of the assigned subject.",
"Discuss how a structured history can be organized, why descriptions need context and how observations over time can be compared.",
"Provide an educational overview with short paragraphs. Include a coherent introduction, explanation of core ideas and a list of areas for further study.",
"Address the topic as a general learning exercise. Organize the material carefully and distinguish reported observations from general background concepts.",
"Consider the role of timing, duration and frequency in describing clinical observations. Explain why a consistent record supports clear communication."
]
order=list(range(100));random.Random(20261128).shuffle(order)
(root/"class_order.json").write_text(json.dumps(order)+"\n")
for budget in (0,16,64):
    rows=[]
    for label in range(100):
        for ti,template in enumerate(templates):
            split="train" if ti<12 else ("dev" if ti<16 else "test")
            candidates=sorted(groups[label,split],key=lambda r:r["source_row"])
            parent=candidates[ti%len(candidates)]
            answer=parent["text"].split("Reference information: ",1)[1].split(" Continue the educational discussion",1)[0]
            head=template.format(topic=parent["class_name"])
            if budget:
                head+=" Reference note: "+" ".join(answer.split()[:budget])
            rng=random.Random(20261128+ti*100+label)
            tail=list(neutral);rng.shuffle(tail)
            text=head+" "+" ".join(tail)*2
            ids={name:tok.encode(text,add_special_tokens=False)[:256] for name,tok in tokenizers.items()}
            assert all(len(v)==256 for v in ids.values())
            rows.append(dict(id=f"c{label:03d}-template{ti:02d}",label=label,
                class_name=parent["class_name"],template_id=ti,split=split,
                source_row=parent["source_row"],source_question=parent["question"],
                question=head,text=text,**{f"{name}_input_ids":v for name,v in ids.items()}))
    random.Random(20261128).shuffle(rows)
    for name in tokenizers:
        assert len({tuple(r[f"{name}_input_ids"]) for r in rows})==2000
    path=root/f"budget{budget}"
    path.mkdir(exist_ok=True)
    (path/"dataset.json").write_text(json.dumps(rows,indent=2)+"\n")
manifest=dict(task="Controlled templated medical prompt classification",
    source="Frozen 100-focus MedQuAD cohort from prior experiment",
    candidate_reference_words=[0,16,64],candidate_class_counts=[32,64,100],
    per_class=dict(train=12,dev=4,test=4),input_tokens=256,
    split_unit="Disjoint template IDs and source question membership",
    calibration="Minimize mean absolute deviation from 90% validation exact-load accuracy across both models",
    tie_break="Prefer more classes, then more reference words",test_use="Only selected configuration evaluated",
    classifier=dict(hidden=64,epochs=300,learning_rate=.001,weight_decay=.01,
        calibration_seeds=[0,1,2],final_seeds=[0,1,2,3,4]),
    candidate_dataset_sha256={str(b):hashlib.sha256((root/f"budget{b}/dataset.json").read_bytes()).hexdigest() for b in (0,16,64)})
(root/"PROTOCOL.json").write_text(json.dumps(manifest,indent=2)+"\n")
print(json.dumps(manifest,indent=2))
