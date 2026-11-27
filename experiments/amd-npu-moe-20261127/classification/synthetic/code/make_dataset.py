"""Balanced synthetic educational prompts, with template-disjoint splits."""
import hashlib
import json
import random
from pathlib import Path
root=Path(__file__).resolve().parents[1]
topics={
"asthma":"asthma, with variable airway narrowing, wheezing and episodes of breathlessness",
"diabetes":"type 2 diabetes, with high blood glucose and altered insulin response",
"migraine":"migraine, with recurrent headache episodes and sensitivity to light",
"hypertension":"hypertension, with persistently raised arterial blood pressure",
"rheumatoid_arthritis":"rheumatoid arthritis, with inflammatory joint pain and stiffness",
"hypothyroidism":"hypothyroidism, with reduced thyroid hormone production and fatigue",
"iron_deficiency_anemia":"iron deficiency anemia, with low iron stores and reduced hemoglobin",
"reflux":"gastroesophageal reflux disease, with stomach contents returning into the esophagus"
}
templates=[
"Prepare a teaching discussion about {topic}. Describe the basic mechanism and explain which observations a student should record.",
"Write a short educational case review focused on {topic}. Organize the discussion around symptoms, history and questions for a clinician.",
"A fictional classroom case concerns {topic}. Explain how the condition is usually described in a general medical textbook.",
"Draft a study guide for a trainee learning about {topic}. Discuss the relationship between the underlying process and the reported symptoms.",
"In a simulated outpatient lesson, the assigned subject is {topic}. Explain which elements of a history would matter for understanding this subject.",
"Create a plain-language explanation of {topic} for an educational handout. Connect the common symptoms to the physiology.",
"The case conference is considering {topic}. Outline a structured discussion of how the condition affects everyday function.",
"Develop a revision note about {topic}. Contrast the common findings with less specific complaints in a hypothetical example.",
"Consider a mock medical interview involving {topic}. List the main areas the interviewer would explore and explain their purpose.",
"The requested seminar topic is {topic}. Summarize the central clinical concepts and the terminology used in teaching.",
"Help organize classroom notes on {topic}. Explain how the signs, symptoms and mechanisms relate to one another.",
"A student wants background reading about {topic}. Provide a concise overview that remains appropriate for a fictional case.",
"Produce a tutorial outline centered on {topic}. Identify the observations that would support a clear case presentation.",
"In an examination practice session, discuss {topic}. Explain how a learner could describe the relevant clinical features precisely.",
"Make a training worksheet about {topic}. Include prompts for thinking about medical history and patterns over time.",
"Describe the teaching points in a hypothetical consultation about {topic}. Explain why careful documentation matters in this setting.",
"The next lecture will cover {topic}. Suggest an accessible way to introduce the condition and connect it to patient experiences.",
"Review a fictional health education scenario concerning {topic}. Present the key concepts in a coherent narrative.",
"For an academic exercise, compare the manifestations and mechanisms associated with {topic}. Use familiar clinical vocabulary.",
"Compose an introductory chapter summary on {topic}. Explain the background a reader needs before studying detailed cases."
]
filler=(" This is a fictional educational exercise with no real patient records. "
"The answer should organize general background, relevant observations and terminology into clear sections. "
"Use complete sentences and explain how a student could compare a history with an examination and a timeline. "
"Discuss the value of recording duration, frequency, context and changes over time. "
"Keep the discussion focused on learning how clinical descriptions are organized and assessed.")
rows=[]
for ti,template in enumerate(templates):
    split="train" if ti<12 else ("dev" if ti<16 else "test")
    for label,(name,topic) in enumerate(topics.items()):
        text=template.format(topic=topic)+filler*5
        rows.append(dict(id=f"template{ti:02d}-{name}",template_id=ti,split=split,
            label=label,class_name=name,text=text))
random.Random(20261127).shuffle(rows)
assert len({r['text'] for r in rows})==len(rows)
(root/'dataset.json').write_text(json.dumps(rows,indent=2)+'\n')
(root/'prompts.txt').write_text(''.join(r['text']+'\n' for r in rows))
manifest=dict(source="locally authored synthetic educational medical topics",
    real_patient_data=False,classes=list(topics),samples=len(rows),
    split_counts={s:sum(r['split']==s for r in rows) for s in ['train','dev','test']},
    input_tokens=256,tokenization="Each model's own tokenizer, truncate before execution",
    split_unit="template identity",randomized_acquisition_seed=20261127,
    input_token_totals_per_model={s:256*sum(r["split"]==s for r in rows) for s in ["train","dev","test"]},
    dataset_sha256=hashlib.sha256((root/'dataset.json').read_bytes()).hexdigest())
(root/'DATASET_MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(manifest)
