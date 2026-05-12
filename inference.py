import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
from transformers import BertTokenizer, BertForSequenceClassification

MODEL_PATH = "./dna_promoter_model"

tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)
model = BertForSequenceClassification.from_pretrained(MODEL_PATH)

model.eval()

id2label = {
    0: "Non-Promoter",
    1: "Promoter"
}


def predict_dna(sequence: str):

    valid_chars = set("ATGC")

    seq_clean = sequence.upper().strip().replace(" ", "")

    invalid = set(seq_clean) - valid_chars

    if invalid:
        return {
            "error": f"Invalid DNA characters: {invalid}"
        }

    if len(seq_clean) == 0:
        return {
            "error": "DNA sequence is empty."
        }

    inputs = tokenizer(
        seq_clean,
        return_tensors="pt",
        truncation=True,
        max_length=128
    )

    with torch.no_grad():

        outputs = model(**inputs)

        logits = outputs.logits

        probs = torch.softmax(logits, dim=-1)

    predicted_id = int(
        torch.argmax(probs, dim=-1).item()
    )

    confidence = float(
        probs[0][predicted_id].item()
    )

    label = id2label[predicted_id]

    has_tata = (
        "TATA" in seq_clean or
        "TATAT" in seq_clean or
        "TATAAA" in seq_clean
    )

    gc_content = (
        seq_clean.count("G") +
        seq_clean.count("C")
    ) / len(seq_clean)

    if label == "Promoter":

        explanation = (
            "Promoter-like DNA pattern detected "
            "with AT-rich characteristics."
        )

    else:

        explanation = (
            "GC-rich non-promoter pattern detected."
        )

    return {

        "predicted_label": label,

        "confidence": round(confidence, 4),

        "gc_content": round(gc_content, 3),

        "has_tata_box": has_tata,

        "sequence_length": len(seq_clean),

        "explanation": explanation,
    }