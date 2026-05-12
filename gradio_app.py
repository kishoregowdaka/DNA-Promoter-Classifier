import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import gradio as gr

from inference import predict_dna

def classify_dna(sequence):

    result = predict_dna(sequence)

    if "error" in result:
        return result["error"], "", ""

    prediction = (
        f"{result['predicted_label']} "
        f"(confidence: {result['confidence']})"
    )

    stats = (
        f"GC Content: {result['gc_content']}\n"
        f"TATA Motif: {result['has_tata_box']}"
    )

    explanation = result["explanation"]

    return prediction, stats, explanation

with gr.Blocks(title="DNA Promoter Classifier") as demo:

    gr.Markdown("# DNA Promoter Region Classifier")

    gr.Markdown(
        "Transformer-based DNA sequence classification prototype."
    )

    dna_input = gr.Textbox(
        label="DNA Sequence",
        lines=3,
        placeholder="Enter DNA sequence..."
    )

    classify_btn = gr.Button("Classify")

    prediction_output = gr.Textbox(label="Prediction")

    stats_output = gr.Textbox(label="Stats")

    explanation_output = gr.Textbox(label="Explanation")

    classify_btn.click(
        fn=classify_dna,
        inputs=dna_input,
        outputs=[
            prediction_output,
            stats_output,
            explanation_output
        ]
    )

demo.launch(server_name="127.0.0.1", server_port=7860)