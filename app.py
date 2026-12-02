import streamlit as st
import base64
import os
import re
import time
import math
import torch
import psutil
import pdfplumber
import numpy as np
import pandas as pd
from datetime import datetime
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModelForCausalLM
from analytics import TextAnalyticsEngine
from plagiarism_detector import HybridPlagiarismDetector

try:
    import docx
    HAS_DOCX = True
except ImportError:
    HAS_DOCX = False

try:
    from duckduckgo_search import DDGS
    HAS_WEB_SEARCH = True
except ImportError:
    HAS_WEB_SEARCH = False

# 1. Page Config & Favicon
page_icon = "logo.png" if os.path.exists("logo.png") else "🛡️"
st.set_page_config(
    page_title="AI & Plagiarism Detector Suite",
    page_icon=page_icon,
    layout="wide"
)

# 2. Persistent Top-Right Logo & Clean UI CSS
def inject_branding(image_path="logo.png"):
    logo_html = ""
    if os.path.exists(image_path):
        with open(image_path, "rb") as f:
            encoded_img = base64.b64encode(f.read()).decode()
        logo_html = f'<img src="data:image/png;base64,{encoded_img}" class="persistent-top-logo" alt="Suite Logo">'

    st.markdown(
        f"""
        <style>
        [data-testid="stToolbar"] {{
            visibility: hidden;
            display: none;
        }}
        footer {{
            visibility: hidden;
        }}
        #MainMenu {{
            visibility: hidden;
        }}
        .persistent-top-logo {{
            position: fixed;
            top: 1.2rem;
            right: 1.5rem;
            z-index: 999999;
            width: 52px;
            height: 52px;
            border-radius: 12px;
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.45);
            border: 1px solid rgba(255, 255, 255, 0.12);
            object-fit: cover;
            background-color: #161b22;
            transition: transform 0.2s ease;
        }}
        .persistent-top-logo:hover {{
            transform: scale(1.06);
        }}
        .highlight-box {{
            background-color: #161b22;
            border: 1px solid #30363d;
            border-radius: 10px;
            padding: 1.2rem;
            line-height: 1.8;
            font-size: 1rem;
        }}
        .ai-high {{
            background-color: rgba(248, 81, 73, 0.28);
            border-bottom: 2px solid #f85149;
            padding: 2px 4px;
            border-radius: 4px;
        }}
        .ai-med {{
            background-color: rgba(210, 153, 34, 0.25);
            border-bottom: 2px solid #d29922;
            padding: 2px 4px;
            border-radius: 4px;
        }}
        </style>
        {logo_html}
        """,
        unsafe_allow_html=True
    )

inject_branding("logo.png")

# 3. Sidebar Controls
with st.sidebar:
    st.header("Suite Controls")
    sensitivity = st.slider(
        "AI Classification Threshold",
        min_value=0.35,
        max_value=0.80,
        value=0.50,
        step=0.05,
        help="Texts scoring at or above this threshold are classified as AI-Generated."
    )
    st.divider()
    st.markdown("**System Telemetry**")
    ram_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    st.caption(
        f"• Active RAM: `{ram_mb:.0f} MB / 1024 MB`\n"
        f"• Context Mode: `Sliding Window (Unlimited)`\n"
        f"• Web Plagiarism: `{'Online' if HAS_WEB_SEARCH else 'Local Corpus'}`"
    )

# 4. Header
st.title("AI Detection & Plagiarism Suite")
st.caption("Calibrated ModernBERT, GPT-2 Perplexity, Stylometric Burstiness & Semantic Plagiarism Engine")

# 5. Cached Model Loader with Dynamic Label Mapping
PRIMARY_MODEL = "rasbt/ai-text-detector-modernbert"
FALLBACK_MODEL = "openai-community/roberta-base-openai-detector"

def resolve_ai_label_index(model_obj):
    """Automatically detects which output logit corresponds to AI/Fake vs Human/Real."""
    id2label = getattr(model_obj.config, "id2label", {}) or {}
    for idx, label in id2label.items():
        lbl = str(label).lower()
        if any(k in lbl for k in ["ai", "fake", "generated", "machine", "bot"]):
            return int(idx)
    for idx, label in id2label.items():
        lbl = str(label).lower()
        if any(k in lbl for k in ["human", "real", "organic"]):
            return 1 - int(idx)
    # Default: for ModernBERT 1 = AI; for OpenAI RoBERTa 0 = Fake
    return 0 if "roberta-base-openai" in str(model_obj.config._name_or_path).lower() else 1

@st.cache_resource(show_spinner="Loading Calibrated AI & Plagiarism Detection Engines...")
def load_engine():
    t0 = time.time()
    active_model_name = PRIMARY_MODEL
    try:
        tokenizer = AutoTokenizer.from_pretrained(PRIMARY_MODEL)
        model = AutoModelForSequenceClassification.from_pretrained(PRIMARY_MODEL)
    except Exception:
        active_model_name = FALLBACK_MODEL
        tokenizer = AutoTokenizer.from_pretrained(FALLBACK_MODEL)
        model = AutoModelForSequenceClassification.from_pretrained(FALLBACK_MODEL)

    model.eval()
    ai_idx = resolve_ai_label_index(model)

    gpt2_tok = AutoTokenizer.from_pretrained("gpt2")
    gpt2_model = AutoModelForCausalLM.from_pretrained("gpt2")
    gpt2_model.eval()

    analytics = TextAnalyticsEngine(model_name="gpt2")
    plagiarism = HybridPlagiarismDetector()
    plagiarism.load_reference_corpus([
        {
            "source": "Academic Paper #104",
            "text": "Artificial intelligence has transformed the landscape of content creation by generating human-like text efficiently across multiple domains."
        },
        {
            "source": "Research Journal #209",
            "text": "Machine learning models rely on statistical patterns and transformer architectures to predict sequential tokens with high accuracy."
        }
    ])
    load_time = round(time.time() - t0, 2)
    return tokenizer, model, ai_idx, active_model_name, gpt2_tok, gpt2_model, analytics, plagiarism, load_time

tokenizer, model, ai_idx, active_model_name, gpt2_tok, gpt2_model, analytics, plagiarism, engine_load_time = load_engine()

# 6. Document Extraction & Calibrated Detection Pipeline
def extract_uploaded_text(uploaded_file):
    if uploaded_file is None:
        return ""
    try:
        uploaded_file.seek(0)
        name = uploaded_file.name.lower()
        if name.endswith(".txt"):
            return uploaded_file.read().decode("utf-8", errors="ignore").strip()
        elif name.endswith(".pdf"):
            with pdfplumber.open(uploaded_file) as pdf:
                return "\n".join(page.extract_text() or "" for page in pdf.pages).strip()
        elif name.endswith(".docx") and HAS_DOCX:
            doc = docx.Document(uploaded_file)
            parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
            for table in doc.tables:
                for row in table.rows:
                    row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                    if row_text:
                        parts.append(row_text)
            return "\n".join(parts).strip()
    except Exception as e:
        st.error(f"Document extraction error: {e}")
    return ""

def split_sentences(text):
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s.strip() for s in sentences if len(s.strip()) > 3]

def score_neural_sliding_window(text, chunk_words=320, overlap_words=60):
    words = text.split()
    if len(words) <= chunk_words:
        chunks = [text]
    else:
        chunks = []
        step = max(1, chunk_words - overlap_words)
        for i in range(0, len(words), step):
            chunk = " ".join(words[i:i + chunk_words])
            if chunk.strip():
                chunks.append(chunk)
            if i + chunk_words >= len(words):
                break

    chunk_probs = []
    weights = []
    for chunk in chunks:
        inputs = tokenizer(chunk, return_tensors="pt", truncation=True, max_length=512)
        with torch.no_grad():
            probs = torch.nn.functional.softmax(model(**inputs).logits, dim=-1)
        chunk_probs.append(probs[0][ai_idx].item())
        weights.append(len(chunk.split()))

    return float(np.average(chunk_probs, weights=weights)), len(chunks)

def compute_gpt2_perplexity(text):
    try:
        encodings = gpt2_tok(text, return_tensors="pt", truncation=True, max_length=512)
        input_ids = encodings.input_ids
        if input_ids.size(1) < 6:
            return 45.0
        with torch.no_grad():
            outputs = gpt2_model(input_ids, labels=input_ids)
            loss = outputs.loss.item()
        return min(float(math.exp(loss)), 500.0)
    except Exception:
        return 45.0

def compute_stylometric_ai_signals(text, sentences):
    """Evaluates sentence length uniformity (low burstiness) and common LLM transition markers."""
    words = re.findall(r'\b\w+\b', text.lower())
    word_count = max(1, len(words))

    # 1. Burstiness (Human writing mixes short 4-word punches with 25-word sentences; AI stays uniform around 14-20 words)
    sent_lengths = [len(s.split()) for s in sentences] if sentences else [word_count]
    burstiness = float(np.std(sent_lengths)) if len(sent_lengths) > 1 else 4.5
    # Low std (< 4.5) -> higher AI signal; High std (> 8.5) -> lower AI signal
    uniformity_ai_score = float(np.clip((8.5 - burstiness) / 6.0, 0.0, 1.0))

    # 2. Common LLM connective/template phrasing density
    ai_markers = [
        r"\bmoreover\b", r"\bfurthermore\b", r"\bin conclusion\b", r"\badditionally\b",
        r"\bit is important to note\b", r"\bit is worth noting\b", r"\bin summary\b",
        r"\bplays a crucial role\b", r"\bdelve into\b", r"\btapestry\b", r"\btestament to\b",
        r"\blandscape of\b", r"\bnavigate the complexities\b", r"\bfoster\b", r"\bunderscores\b",
        r"\bcomprehensive\b", r"\bparamount\b", r"\bpivotal\b", r"\bstreamline\b"
    ]
    marker_hits = sum(len(re.findall(pattern, text.lower())) for pattern in ai_markers)
    marker_density = (marker_hits / word_count) * 100.0  # hits per 100 words
    marker_ai_score = float(np.clip(marker_density / 2.2, 0.0, 1.0))

    # 3. Lexical Diversity (Type-Token Ratio)
    ttr = len(set(words)) / word_count

    return burstiness, uniformity_ai_score, marker_ai_score, marker_hits, ttr

@st.cache_data(show_spinner=False)
def run_calibrated_ai_analysis(text):
    t_start = time.time()
    sentences = split_sentences(text)

    # Signal 1: Modern Neural Classifier (55% weight)
    neural_prob, chunk_count = score_neural_sliding_window(text)

    # Signal 2: GPT-2 Perplexity Predictability (20% weight)
    # Modern AI typically scores between 8 and 28 perplexity; human prose typically scores 35 to 90+
    perplexity = compute_gpt2_perplexity(text)
    ppl_ai_prob = float(np.clip((52.0 - perplexity) / 40.0, 0.0, 1.0))

    # Signal 3 & 4: Burstiness Uniformity (15%) & LLM Marker Density (10%)
    burstiness, uniformity_ai_prob, marker_ai_prob, marker_hits, ttr = compute_stylometric_ai_signals(text, sentences)

    # Calibrated Ensemble Fusion
    final_ai_prob = (
        0.55 * neural_prob +
        0.20 * ppl_ai_prob +
        0.15 * uniformity_ai_prob +
        0.10 * marker_ai_prob
    )
    final_ai_prob = float(np.clip(final_ai_prob, 0.01, 0.99))

    # Sentence-level scoring (blending neural sentence score with sentence-level marker check)
    sentence_scores = []
    if sentences:
        for i in range(0, len(sentences), 32):
            batch = sentences[i:i + 32]
            batch_inputs = tokenizer(
                batch,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=256
            )
            with torch.no_grad():
                batch_probs = torch.nn.functional.softmax(model(**batch_inputs).logits, dim=-1)
            for idx, sent in enumerate(batch):
                s_neural = batch_probs[idx][ai_idx].item()
                # Calibrate individual sentence score toward document context to avoid isolated sentence noise
                s_calibrated = float(np.clip(0.75 * s_neural + 0.25 * final_ai_prob, 0.01, 0.99))
                sentence_scores.append((sent, s_calibrated))

    latency_ms = round((time.time() - t_start) * 1000, 1)

    return {
        "final_ai_prob": final_ai_prob,
        "neural_prob": neural_prob,
        "ppl_ai_prob": ppl_ai_prob,
        "uniformity_ai_prob": uniformity_ai_prob,
        "marker_ai_prob": marker_ai_prob,
        "perplexity": perplexity,
        "burstiness": burstiness,
        "marker_hits": marker_hits,
        "ttr": ttr,
        "chunk_count": chunk_count,
        "sentence_scores": sentence_scores,
        "word_count": len(text.split()),
        "sentence_count": len(sentences),
        "latency_ms": latency_ms
    }

# 7. Main Tabs
tab1, tab2, tab3 = st.tabs([
    "🤖 AI Content Detector",
    "🔍 Plagiarism & Web Checker",
    "🛠️ Technical Diagnostics & Support"
])

with tab1:
    col_in, col_up = st.columns([3, 1])
    with col_up:
        allowed_types = ["txt", "pdf"] + (["docx"] if HAS_DOCX else [])
        uploaded = st.file_uploader("Upload Document", type=allowed_types, key="ai_file")

    if uploaded is not None:
        file_id = f"{uploaded.name}_{uploaded.size}"
        if st.session_state.get("last_uploaded_id") != file_id:
            extracted = extract_uploaded_text(uploaded)
            st.session_state["ai_input"] = extracted
            st.session_state["last_uploaded_id"] = file_id
            if not extracted:
                st.warning("No readable text found in this file (it may be a scanned image PDF).")

    with col_in:
        input_text = st.text_area(
            "Paste text or upload a file (100+ words recommended for highest accuracy):",
            height=230,
            key="ai_input"
        )

    if st.button("Analyze AI Probability", type="primary", use_container_width=True):
        if len(input_text.strip()) < 30:
            st.warning("Please enter or upload at least 30 characters for a reliable scan.")
        else:
            with st.spinner("Running 4-signal calibrated AI & human authorship analysis..."):
                res = run_calibrated_ai_analysis(input_text)
                ai_prob = res["final_ai_prob"]
                human_prob = 1.0 - ai_prob

                # Clear Classification Banner
                if ai_prob >= 0.70:
                    st.error(f"🤖 **High Likelihood of AI-Generated Content ({ai_prob:.1%} AI / {human_prob:.1%} Human)**")
                elif ai_prob >= sensitivity:
                    st.warning(f"⚠️ **Mixed or Likely AI-Assisted Content ({ai_prob:.1%} AI / {human_prob:.1%} Human)**")
                else:
                    st.success(f"👤 **Likely Human-Written Content ({human_prob:.1%} Human / {ai_prob:.1%} AI)**")

                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("AI Probability", f"{ai_prob:.1%}")
                m2.metric("Human Probability", f"{human_prob:.1%}")
                m3.metric("Neural Detector", f"{res['neural_prob']:.1%}", help=f"Model: {active_model_name}")
                m4.metric("GPT-2 Perplexity", f"{res['perplexity']:.1f}", help="<28 = predictable AI; >40 = varied human phrasing")
                m5.metric("Burstiness", f"{res['burstiness']:.1f}", help="Higher (>6.5) = human sentence variation")

                st.progress(ai_prob)

                # Signal Breakdown Bar
                with st.expander("Signal-by-Signal Breakdown (Why this score was assigned)", expanded=True):
                    b1, b2, b3, b4 = st.columns(4)
                    b1.metric("1. Transformer Model (55%)", f"{res['neural_prob']:.1%}")
                    b2.metric("2. Perplexity Predictability (20%)", f"{res['ppl_ai_prob']:.1%}")
                    b3.metric("3. Sentence Uniformity (15%)", f"{res['uniformity_ai_prob']:.1%}")
                    b4.metric("4. AI Phrasing Markers (10%)", f"{res['marker_ai_prob']:.1%}", delta=f"{res['marker_hits']} markers", delta_color="off")

                st.subheader("Sentence-by-Sentence Highlighting")
                st.caption("🔴 High AI likelihood (>70%)   🟡 Moderate AI likelihood (50%–70%)   ⚪ Likely Human")

                highlighted_parts = []
                flagged_count = 0
                for sent, score in res["sentence_scores"]:
                    if score >= 0.70:
                        flagged_count += 1
                        highlighted_parts.append(f'<span class="ai-high" title="AI Score: {score:.1%}">{sent}</span>')
                    elif score >= 0.50:
                        flagged_count += 1
                        highlighted_parts.append(f'<span class="ai-med" title="AI Score: {score:.1%}">{sent}</span>')
                    else:
                        highlighted_parts.append(sent)

                st.markdown(f'<div class="highlight-box">{" ".join(highlighted_parts)}</div>', unsafe_allow_html=True)

                with st.expander("View Sentence Data Table & Export Audit Report"):
                    df = pd.DataFrame(res["sentence_scores"], columns=["Sentence", "AI Probability"])
                    df["Verdict"] = df["AI Probability"].map(lambda x: "AI" if x >= 0.70 else ("Mixed" if x >= 0.50 else "Human"))
                    df["AI Probability"] = df["AI Probability"].map(lambda x: f"{x:.1%}")
                    st.dataframe(df, use_container_width=True)

                    report_text = (
                        f"AI & PLAGIARISM DETECTION SUITE - CALIBRATED AUDIT REPORT\n"
                        f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
                        f"Primary Model: {active_model_name} (AI Logit Index: {ai_idx})\n"
                        f"Words: {res['word_count']} | Sentences: {res['sentence_count']} | Latency: {res['latency_ms']} ms\n"
                        f"Calibrated AI Probability: {ai_prob:.1%} | Human Probability: {human_prob:.1%}\n"
                        f"Breakdown -> Neural: {res['neural_prob']:.1%} | Perplexity: {res['perplexity']:.1f} | Burstiness: {res['burstiness']:.1f} | Markers: {res['marker_hits']}\n"
                        f"Flagged Sentences: {flagged_count}/{res['sentence_count']}\n"
                    )
                    st.download_button(
                        label="Download Audit Report (.txt)",
                        data=report_text,
                        file_name="ai_detection_audit.txt",
                        mime="text/plain"
                    )

with tab2:
    st.subheader("Semantic Vector & Live Web Plagiarism Scan")
    scan_mode = st.radio(
        "Scan Mode",
        ["Local Reference Corpus (FAISS)", "Live Web Snippet Search + Local Corpus"],
        horizontal=True
    )

    with st.expander("➕ Add Custom Reference Sources to Local Corpus"):
        custom_source_name = st.text_input("Source Title", placeholder="e.g., Research Paper / Reference Doc")
        custom_source_text = st.text_area("Reference Text", height=100)
        if st.button("Add to Reference Index"):
            if custom_source_name.strip() and custom_source_text.strip():
                plagiarism.load_reference_corpus([{"source": custom_source_name.strip(), "text": custom_source_text.strip()}])
                st.success(f"Added '{custom_source_name}' to active FAISS index.")

    plag_text = st.text_area("Paste text to check for plagiarism:", height=210, key="plag_input")
    if st.button("Scan for Plagiarism", type="primary", use_container_width=True):
        if len(plag_text.strip()) < 20:
            st.warning("Please enter at least 20 characters to scan.")
        else:
            if scan_mode.startswith("Live Web") and HAS_WEB_SEARCH:
                with st.spinner("Querying live web sources & indexing snippets..."):
                    sample_sentences = split_sentences(plag_text)[:3]
                    web_docs = []
                    try:
                        with DDGS() as ddgs:
                            for s in sample_sentences:
                                query = f'"{s[:120]}"'
                                for r in ddgs.text(query, max_results=2):
                                    web_docs.append({
                                        "source": f"{r.get('title', 'Web Source')} ({r.get('href', '')})",
                                        "text": r.get("body", "")
                                    })
                        if web_docs:
                            plagiarism.load_reference_corpus(web_docs)
                            st.info(f"Indexed {len(web_docs)} live web snippet(s) into FAISS.")
                    except Exception as e:
                        st.warning(f"Web search rate-limited; falling back to local corpus. ({e})")

            with st.spinner("Running hybrid semantic & n-gram similarity scan..."):
                results = plagiarism.check_plagiarism(plag_text)
                if isinstance(results, dict):
                    score = results.get("overall_similarity", results.get("similarity_score", 0))
                    st.metric("Overall Similarity Score", f"{score:.1%}" if isinstance(score, float) and score <= 1 else f"{score}%")
                    st.json(results)
                else:
                    st.write(results)

with tab3:
    st.subheader("System Health & Technical Diagnostics")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Active Classifier", active_model_name.split("/")[-1])
    c2.metric("AI Label Index", f"Index {ai_idx}")
    c3.metric("RAM Footprint", f"{ram_mb:.0f} MB")
    c4.metric("Cold-Start Time", f"{engine_load_time}s")

    st.markdown("### Calibrated 4-Signal Pipeline")
    st.table(pd.DataFrame([
        {"Signal": "1. ModernBERT Classifier", "Weight": "55%", "Role": "Detects modern ChatGPT, Claude & Gemini token patterns"},
        {"Signal": "2. GPT-2 Perplexity", "Weight": "20%", "Role": "Measures next-token predictability (<28 indicates AI)"},
        {"Signal": "3. Sentence Burstiness", "Weight": "15%", "Role": "Flags uniform sentence length pacing typical of LLMs"},
        {"Signal": "4. LLM Marker Density", "Weight": "10%", "Role": "Detects overused AI discourse connectors and templates"}
    ]))
