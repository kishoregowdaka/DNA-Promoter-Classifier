import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import random
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
)
from datasets import Dataset, DatasetDict

# ------------------------------------------------------------------
# 1. Generate synthetic DNA promoter dataset
# ------------------------------------------------------------------

def generate_dna(length, weights=None):
    if weights is None:
        weights = [1, 1, 1, 1]
    return "".join(random.choices("ATGC", weights=weights, k=length))

def generate_promoter(length=120):
    seq = []
    seq.append(random.choice(["TATAAA", "TATATA", "TATAAT", "TATATT", "TATAAG"]))
    remaining = length - sum(len(s) for s in seq)
    seq.append(generate_dna(remaining, weights=[4, 4, 1, 1]))
    return "".join(seq)

def generate_non_promoter(length=120):
    seq = []
    for _ in range(6):
        block = random.choice(["GCGC", "CGCG", "GCGCG", "CGCGC"])
        seq.append(block)

    remaining = length - sum(len(s) for s in seq)
    seq.append(generate_dna(remaining, weights=[1, 1, 5, 5]))

    random.shuffle(seq)
    return "".join(seq)

def make_synthetic_dataset(n_samples=400, seq_len=120, seed=42):
    random.seed(seed)
    np.random.seed(seed)

    texts, labels = [], []

    for _ in range(n_samples // 2):
        texts.append(generate_promoter(seq_len))
        labels.append(1)

    for _ in range(n_samples // 2):
        texts.append(generate_non_promoter(seq_len))
        labels.append(0)

    return texts, labels

texts, labels = make_synthetic_dataset(n_samples=200, seq_len=80)

train_texts, test_texts, train_labels, test_labels = train_test_split(
    texts,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

train_dataset = Dataset.from_dict({
    "text": train_texts,
    "label": train_labels
})

test_dataset = Dataset.from_dict({
    "text": test_texts,
    "label": test_labels
})

datasets = DatasetDict({
    "train": train_dataset,
    "test": test_dataset
})

print(f"Train samples: {len(train_dataset)}")
print(f"Test samples: {len(test_dataset)}")

# ------------------------------------------------------------------
# 2. Model
# ------------------------------------------------------------------

model_name = "prajjwal1/bert-tiny"

id2label = {
    0: "Non-Promoter",
    1: "Promoter"
}

label2id = {
    "Non-Promoter": 0,
    "Promoter": 1
}

tokenizer = BertTokenizer.from_pretrained(model_name)

model = BertForSequenceClassification.from_pretrained(
    model_name,
    num_labels=2,
    id2label=id2label,
    label2id=label2id,
)

# ------------------------------------------------------------------
# 3. Tokenization
# ------------------------------------------------------------------

def preprocess(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=128
    )

tokenized_datasets = datasets.map(preprocess, batched=True)
tokenized_datasets = tokenized_datasets.remove_columns(["text"])

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

# ------------------------------------------------------------------
# 4. Metrics
# ------------------------------------------------------------------

def compute_metrics(eval_pred):
    logits, labels = eval_pred

    preds = np.argmax(logits, axis=-1)

    acc = accuracy_score(labels, preds)

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        preds,
        average="binary",
        pos_label=1,
        zero_division=0
    )

    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }

# ------------------------------------------------------------------
# 5. Training
# ------------------------------------------------------------------

training_args = TrainingArguments(
    output_dir="./dna_promoter_model",
    num_train_epochs=1,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=8,
    learning_rate=2e-5,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_strategy="steps",
    logging_steps=5,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    disable_tqdm=True,
    push_to_hub=False,
    use_cpu=True,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["test"],
    processing_class=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

# ------------------------------------------------------------------
# 6. Train
# ------------------------------------------------------------------

trainer.train()

# ------------------------------------------------------------------
# 7. Evaluate
# ------------------------------------------------------------------

metrics = trainer.evaluate()

print("\n=== Final Metrics ===")

for k, v in metrics.items():
    print(f"{k}: {v}")

# ------------------------------------------------------------------
# 8. Save
# ------------------------------------------------------------------

trainer.save_model("./dna_promoter_model")
tokenizer.save_pretrained("./dna_promoter_model")

print("\nModel saved successfully!")