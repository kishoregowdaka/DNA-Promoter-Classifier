import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import gradio as gr
from inference import predict_dna


# =========================================================
# PAGE NAVIGATION (Instant Updates via gr.Column)
# =========================================================

def show_home():
    return (
        gr.Column(visible=True),
        gr.Column(visible=False),
        gr.Column(visible=False)
    )

def show_about():
    return (
        gr.Column(visible=False),
        gr.Column(visible=True),
        gr.Column(visible=False)
    )

def show_analysis():
    return (
        gr.Column(visible=False),
        gr.Column(visible=False),
        gr.Column(visible=True)
    )


# =========================================================
# DNA CLASSIFICATION + EXPLAINABLE AI
# =========================================================

def classify_dna(sequence):
    result = predict_dna(sequence)

    if "error" in result:
        return result["error"], "", "", "", "", "", "", ""

    prediction = result["predicted_label"]
    confidence = result["confidence"]
    confidence_percent = round(confidence * 100, 2)
    gc_content = result["gc_content"]
    tata = result["has_tata_box"]

    if prediction == "Promoter":
        status = "🟢 Promoter Region Detected"
        expression = "HIGH probability of gene-expression initiation."
        biological_role = "Promoter regions help RNA polymerase bind to DNA and initiate transcription."
    else:
        status = "🔴 Non-Promoter Region"
        expression = "LOW probability of transcription initiation."
        biological_role = "Sequence lacks major promoter patterns required for transcription initiation."

    gc_percent = round(gc_content * 100, 2)
    if gc_content > 0.60:
        gc_analysis = "GC-rich sequence detected. Promoters are usually less GC dense."
    elif gc_content < 0.35:
        gc_analysis = "AT-rich sequence detected which is commonly associated with promoter motifs."
    else:
        gc_analysis = "Balanced GC composition detected."

    if tata:
        tata_analysis = "TATA-box motif detected. This is a strong promoter indicator."
    else:
        tata_analysis = "No TATA-box motif detected."

    reasoning = f"""Model Confidence: {confidence_percent}%

Reasoning:
• {gc_analysis}
• {tata_analysis}

The transformer model analyzed nucleotide ordering, motif positioning, and sequence composition patterns before generating the final classification."""

    biological_interpretation = f"""Biological Role:
{biological_role}

Gene Expression Analysis:
{expression}"""

    sequence_summary = f"""Sequence Length: {len(sequence)}
GC Content: {gc_percent}%
TATA Motif Present: {tata}
Predicted Region: {prediction}"""

    filled = int(confidence_percent // 10)
    empty = 10 - filled
    confidence_bar = "🟩" * filled + "⬜" * empty + f" {confidence_percent}%"

    return (
        status,
        f"{confidence_percent}%",
        sequence_summary,
        reasoning,
        biological_interpretation,
        confidence_bar,
        gc_analysis,
        tata_analysis
    )


# =========================================================
# CUSTOM CSS
# =========================================================

custom_css = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

body, .gradio-container {
    background-color:#060b16 !important;
    font-family:'Inter',sans-serif !important;
    color:white !important;
    margin:0 !important;
    padding:0 !important;
    max-width:100% !important;
}

footer { display:none !important; }
.gradio-container > .main { padding:0 !important; }

/* NAVBAR - FORCED FULL WIDTH */
.top-nav {
    display:flex; justify-content:space-between; align-items:center;
    padding:20px 55px; background:rgba(17,20,29,0.96);
    border-bottom:1px solid rgba(255,255,255,0.06); box-shadow:0 4px 20px rgba(0,0,0,0.45);
    margin-bottom:35px; position:sticky; top:0; z-index:100;
    width: 100vw; margin-left: calc(-50vw + 50%); box-sizing: border-box;
}
.nav-logo { font-size:22px; font-weight:700; display:flex; align-items:center; gap:10px; }
.nav-links { display:flex; gap:35px; }
.nav-links a { color:#cbd5e1; text-decoration:none; font-size:15px; font-weight:600; cursor:pointer; transition:0.25s; }
.nav-links a:hover { color:white; }

/* HIDDEN ELEMENTS TRICK */
.hidden-buttons { display: none !important; }

/* ==========================================================
   PURE HTML/CSS HERO SECTION 
   ========================================================== */
.hero-wrapper { padding:0 40px; }

.hero-container {
    display: flex;
    gap: 30px;
    width: 100%;
    margin-bottom: 30px;
}

/* Left Side: The Card */
.hero-left {
    flex: 1;
    background: #111827;
    border: 1px solid #1f2937;
    border-radius: 24px;
    padding: 40px 45px;
    display: flex;
    flex-direction: column;
    justify-content: center;
}

/* Right Side: Image + Button Container */
.hero-right {
    flex: 1;
    display: flex;
    flex-direction: column;
    gap: 20px;
}

/* The Image: Automatically grows to match left card height */
.hero-image {
    flex-grow: 1; 
    border-radius: 24px;
    background-image: url('https://images.unsplash.com/photo-1532187643603-ba119ca4109e?q=80&w=1200&auto=format&fit=crop');
    background-size: cover;
    background-position: center;
    border: 1px solid #1f2937;
    min-height: 300px;
}

/* The HTML Button */
.hero-btn {
    background: linear-gradient(90deg, #8b5cf6, #3b82f6);
    border: none;
    color: white;
    font-weight: 700;
    border-radius: 14px;
    height: 55px;
    width: 100%;
    font-size: 16px;
    cursor: pointer;
    box-shadow: 0 10px 25px rgba(99,102,241,0.35);
    transition: all 0.25s ease;
    font-family: 'Inter', sans-serif;
    flex-shrink: 0;
}
.hero-btn:hover {
    transform: translateY(-2px);
    opacity: 0.95;
}

/* Typography inside the HTML Hero */
.hero-badge {
    background:rgba(139,92,246,0.15); border:1px solid rgba(139,92,246,0.3); color:#c4b5fd;
    padding:7px 16px; border-radius:999px; display:inline-block; font-size:13px; font-weight:700; margin-bottom:24px; width: fit-content;
}
.hero-title { font-size:52px; font-weight:800; line-height:1.1; margin-top:0; margin-bottom:16px; }
.text-gradient { background:linear-gradient(90deg, #60a5fa, #a78bfa); -webkit-background-clip:text; -webkit-text-fill-color:transparent; }
.hero-subtitle { font-size:18px; font-weight:600; color:white; margin-bottom:16px; }
.hero-desc { color:#94a3b8; font-size:15px; line-height:1.6; margin-bottom:24px; }
.key-features-title { color:#c4b5fd; font-size:14px; font-weight:700; margin-bottom:14px; }
.features-grid { display:grid; grid-template-columns:1fr 1fr; gap:12px; margin-bottom:0;}
.feature-item { display:flex; align-items:center; gap:8px; color:#e2e8f0; font-size:14px; }
.check-icon { color:#60a5fa; }


/* GRADIO BUTTONS (For Analysis Page) */
.btn-primary {
    background:linear-gradient(90deg, #8b5cf6, #3b82f6) !important; border:none !important; color:white !important;
    font-weight:700 !important; border-radius:14px !important; height:50px !important; width:250px !important; max-width: 250px !important;
    margin-top:25px !important; box-shadow:0 10px 25px rgba(99,102,241,0.35) !important; transition:all 0.25s ease !important;
}
.btn-primary:hover { transform:translateY(-2px); opacity:0.95 !important; }

.btn-example {
    background:#1e293b !important; border:1px solid #334155 !important; color:#cbd5e1 !important;
    font-size:13px !important; border-radius:8px !important; padding:8px !important; transition:all 0.2s !important;
}
.btn-example:hover { background:#334155 !important; color:white !important; }


/* CARDS */
.bottom-cards-wrapper { padding:0 40px 40px 40px; }
.info-card { background:#111827; border:1px solid #1f2937; border-radius:18px; padding:25px; display:flex; gap:20px; }
.icon-wrapper { width:60px; height:60px; border-radius:50%; display:flex; align-items:center; justify-content:center; font-size:24px; flex-shrink: 0;}
.icon-wrapper.blue { background:rgba(59,130,246,0.12); }
.icon-wrapper.purple { background:rgba(168,85,247,0.12); }
.icon-wrapper.indigo { background:rgba(99,102,241,0.12); }
.info-card h4 { margin:0 0 8px 0; font-size:18px; }
.info-card p { margin:0; color:#94a3b8; line-height:1.6; font-size:14px; }

/* ABOUT */
.about-container { background:#111827; border:1px solid #1f2937; border-radius:24px; padding:50px; max-width:1000px; margin:auto; color:#cbd5e1; line-height:1.8; }
.about-container h1 { font-size:40px; margin-bottom:30px; margin-top:0; color: #ffffff;}
.about-container h2 { color:#c4b5fd; margin-top:35px; font-size:24px; }

/* ANALYSIS */
.analysis-box textarea { background:#0f172a !important; border:1px solid #1f2937 !important; color:white !important; }

/* FOOTER */
.app-footer { text-align:center; color:#64748b; padding:20px; margin-top:20px; }
"""


# =========================================================
# APP
# =========================================================

with gr.Blocks() as demo:

    # --- THE FIX: KEEP BUTTONS IN DOM BUT HIDE THEM WITH CSS ---
    with gr.Row(elem_classes="hidden-buttons"):
        btn_nav_home = gr.Button(elem_id="hidden-home-btn")
        btn_nav_about = gr.Button(elem_id="hidden-about-btn")
        btn_start_hidden = gr.Button(elem_id="hidden-start-btn")

    # =====================================================
    # NAVBAR
    # =====================================================
    gr.HTML("""
    <div class="top-nav">
        <div class="nav-logo">🧬 Genomic AI Analyzer</div>
        <div class="nav-links">
            <a onclick="const btn = document.getElementById('hidden-home-btn'); (btn.tagName === 'BUTTON' ? btn : btn.querySelector('button')).click();">Home</a>
            <a onclick="const btn = document.getElementById('hidden-about-btn'); (btn.tagName === 'BUTTON' ? btn : btn.querySelector('button')).click();">About</a>
            <a>How it Works</a>
            <a>Contact</a>
        </div>
    </div>
    """)

    # =====================================================
    # LANDING PAGE
    # =====================================================
    with gr.Column(visible=True, elem_classes="hero-wrapper") as landing_page:
        
        # 100% PURE HTML/CSS HERO SECTION 
        gr.HTML("""
        <div class="hero-container">
            <div class="hero-left">
                <div class="hero-badge">✨ AI-Powered Genomics</div>
                <div class="hero-title">Genomic AI<br><span class="text-gradient">Analyzer</span></div>
                <div class="hero-subtitle">Transformer-Based DNA Promoter Classification Platform</div>
                <div class="hero-desc">This AI-powered system analyzes genomic DNA sequences and predicts promoter regions associated with gene expression initiation.</div>
                <div class="key-features-title">Key Features</div>
                <div class="features-grid">
                    <div class="feature-item"><span class="check-icon">✓</span> DNA Sequence Classification</div>
                    <div class="feature-item"><span class="check-icon">✓</span> Confidence Estimation</div>
                    <div class="feature-item"><span class="check-icon">✓</span> Explainable AI</div>
                    <div class="feature-item"><span class="check-icon">✓</span> Biological Interpretation</div>
                    <div class="feature-item"><span class="check-icon">✓</span> Transformer-Based Genomics</div>
                    <div class="feature-item"><span class="check-icon">✓</span> Promoter Detection</div>
                </div>
            </div>
            
            <div class="hero-right">
                <div class="hero-image"></div>
                <button class="hero-btn" onclick="const btn = document.getElementById('hidden-start-btn'); (btn.tagName === 'BUTTON' ? btn : btn.querySelector('button')).click();">🧬 Start DNA Analysis ➔</button>
            </div>
        </div>
        """)

        with gr.Row(elem_classes="bottom-cards-wrapper"):
            gr.HTML("""
            <div style="display:grid; grid-template-columns:1fr 1fr 1fr; gap:20px; width:100%;">
                <div class="info-card"><div class="icon-wrapper blue">⚡</div><div><h4>Fast & Accurate</h4><p>Real-time prediction using lightweight models.</p></div></div>
                <div class="info-card"><div class="icon-wrapper purple">🧠</div><div><h4>Explainable AI</h4><p>Provides biological reasoning and sequence insights.</p></div></div>
                <div class="info-card"><div class="icon-wrapper indigo">🛡️</div><div><h4>Secure & Reliable</h4><p>Built with best practices for reliable genomic analysis.</p></div></div>
            </div>
            """)
        gr.HTML("<div class='app-footer'>🧬 Built with Gradio • 🚀 AI Powered • ⚙️ Research Prototype</div>")


    # =====================================================
    # ABOUT PAGE (Polished & Expanded)
    # =====================================================
    with gr.Column(visible=False, elem_classes="hero-wrapper") as about_page:
        gr.HTML("""
        <div class="about-container">
            <h1 style="margin-top:0;">🧬 About Genomic AI Analyzer</h1>
            <p style="font-size: 18px; color: #94a3b8; border-bottom: 1px solid #1f2937; padding-bottom: 20px;">
                Automating biological sequence analysis to assist researchers in understanding genetic functions efficiently and accurately.
            </p>

            <h2>The Biological Context</h2>
            <p>DNA (Deoxyribonucleic Acid) contains the biological instructions required for growth, protein production, and cell functioning, written in four nucleotide bases: <strong>A, T, G, and C</strong>. Inside this massive genetic code, there are functional regions that perform specific tasks.</p>
            <p>A <strong>Promoter Region</strong> acts as a critical "start signal" for genes. It dictates to the cell exactly where gene transcription should begin, effectively controlling gene activation. Identifying these regions is the foundational step in understanding how genetic abnormalities lead to complex diseases like cancer or inherited disorders.</p>

            <h2>The Genomic Bottleneck</h2>
            <p>Modern DNA datasets are incredibly massive, containing millions to billions of nucleotide sequences. Manually identifying promoter regions within this vast sea of data is labor-intensive, error-prone, and a major bottleneck in modern genetic research.</p>

            <h2>Our Machine Learning Solution</h2>
            <p>To solve this, our project leverages Machine Learning to automate sequence classification. Because DNA sequences possess a sequential "grammar," we treat them similarly to text data. By utilizing a <strong>lightweight Transformer-based architecture</strong> (similar to advanced NLP models), our AI learns complex biological patterns from labeled sequence datasets.</p>
            
            <div style="background: #0f172a; padding: 15px; border-radius: 12px; border: 1px solid #1e293b; margin: 20px 0; font-family: monospace; color: #60a5fa; text-align: center;">
                Raw DNA Sequence ➔ Tokenization ➔ Transformer Attention ➔ Classification ➔ Explainable Output
            </div>

            <h2>Real-World Impact & Applications</h2>
            <p>By automating the identification of promoter regions, this tool is designed to accelerate discoveries for multiple industries:</p>
            <ul style="color: #cbd5e1; line-height: 1.8; margin-top: 10px;">
                <li><strong style="color: white;">Medical Researchers & Geneticists:</strong> Analyzing disease markers and mapping genetic mutations.</li>
                <li><strong style="color: white;">Bioinformatics & Pharma:</strong> Speeding up drug discovery and target identification pipelines.</li>
                <li><strong style="color: white;">Biotechnology & Agriculture:</strong> Assisting in gene engineering and precision crop modification.</li>
            </ul>
        </div>
        """)

    # =====================================================
    # ANALYSIS PAGE
    # =====================================================
    with gr.Column(visible=False, elem_classes="hero-wrapper") as analysis_page:
        gr.HTML("""
        <div style='text-align:center; margin-bottom:35px;'>
            <h1 style='font-size:42px; font-weight:800; margin-bottom:10px; margin-top:0;'>🔬 DNA Analysis Dashboard</h1>
            <p style='color:#94a3b8; font-size:16px;'>Enter a genomic DNA sequence and let the AI identify promoter regions with biological reasoning.</p>
        </div>
        """)

        with gr.Row():
            # LEFT SIDE - INPUT
            with gr.Column(scale=1):
                dna_input = gr.Textbox(label="DNA Sequence", lines=10, placeholder="Paste genomic DNA sequence (A/T/G/C)...", elem_classes="analysis-box")
                analyze_btn = gr.Button("🧬 Analyze Sequence", elem_classes="btn-primary")
                
                gr.HTML("<h3 style='margin-top:20px; margin-bottom: 10px; color:#c4b5fd; font-size:16px; font-weight:600;'>🧪 Load Example Sequences</h3>")
                
                with gr.Row():
                    ex1_btn = gr.Button("Load Promoter Motif", elem_classes="btn-example")
                    ex2_btn = gr.Button("Load GC-Rich Motif", elem_classes="btn-example")

            # RIGHT SIDE - OUTPUTS
            with gr.Column(scale=1):
                prediction_output = gr.Markdown()
                confidence_output = gr.Textbox(label="Confidence", lines=1)
                confidence_bar_output = gr.Textbox(label="AI Confidence", lines=1)
                stats_output = gr.Textbox(label="Sequence Statistics", lines=4)
                explanation_output = gr.Textbox(label="🧠 Explainable AI Reasoning", lines=8)
                gc_output = gr.Textbox(label="GC Content Analysis", lines=3)
                tata_output = gr.Textbox(label="TATA Motif Analysis", lines=3)
                biological_output = gr.Textbox(label="🧬 Biological Interpretation", lines=6)

    # =====================================================
    # EVENTS
    # =====================================================

    ex1_btn.click(fn=lambda: "TATAAATAATAATATTAATTAATTCTATATATAGTATCATTAGTTAATATAATTATTAATTAATTAATTCTATATATAGTATCATTAGTTAATATAAT", outputs=dna_input)
    ex2_btn.click(fn=lambda: "GCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGCGC", outputs=dna_input)

    # QUEUE=FALSE IS THE FIX FOR THE BLANK SCREEN BUG
    btn_nav_home.click(fn=show_home, outputs=[landing_page, about_page, analysis_page], queue=False)
    btn_nav_about.click(fn=show_about, outputs=[landing_page, about_page, analysis_page], queue=False)
    btn_start_hidden.click(fn=show_analysis, outputs=[landing_page, about_page, analysis_page], queue=False)

    analyze_btn.click(
        fn=classify_dna,
        inputs=dna_input,
        outputs=[
            prediction_output,
            confidence_output,
            stats_output,
            explanation_output,
            biological_output,
            confidence_bar_output,
            gc_output,
            tata_output
        ]
    )


# =========================================================
# LAUNCH
# =========================================================
if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=True,
        theme=gr.themes.Base(),
        css=custom_css
    )