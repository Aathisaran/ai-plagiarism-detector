import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from analytics import TextAnalyticsEngine
from plagiarism_detector import HybridPlagiarismDetector

st.set_page_config(page_title="AI & Plagiarism Detector", layout="wide")

MODEL_NAME = "openai-community/roberta-base-openai-detector"

@st.cache_resource
def load_engine():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    model.eval()
    analytics = TextAnalyticsEngine(model_name="gpt2")
    plagiarism = HybridPlagiarismDetector()
    return tokenizer, model, analytics, plagiarism

tokenizer, model, analytics, plagiarism = load_engine()

# Automatically resolve AI probability index from model metadata
ai_label_idx = 0
if hasattr(model.config, 'id2label'):
    for idx, label in model.config.id2label.items():
        if 'fake' in label.lower() or 'ai' in label.lower():
            ai_label_idx = idx
            break

st.title("AI Detection & Plagiarism Suite")
st.caption("ZeroGPT & Grammarly Inspired Multi-Signal Analytics Engine")

text_input = st.text_area("Paste text to analyze (100+ words recommended):", height=220)

if st.button("Analyze Document", type="primary"):
    if not text_input.strip():
        st.warning("Please paste text first.")
    else:
        with st.spinner("Analyzing text with PyTorch & GPT-2..."):
            stats = analytics.calculate_perplexity_and_burstiness(text_input)
            readability = analytics.calculate_readability(text_input)

            sentences = [s.strip() for s in text_input.split('.') if s.strip()]
            ai_scores = []
            for sent in sentences:
                inputs = tokenizer(sent, return_tensors="pt", truncation=True, max_length=512)
                with torch.no_grad():
                    outputs = model(**inputs)
                    probs = torch.softmax(outputs.logits, dim=-1)[0]
                    ai_scores.append(probs[ai_label_idx].item())
            
            overall_ai = (sum(ai_scores) / len(ai_scores) * 100) if ai_scores else 0

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("AI Score", f"{overall_ai:.1f}%")
            c2.metric("Perplexity", stats["perplexity"])
            c3.metric("Burstiness", stats["burstiness"])
            c4.metric("Grade Level", readability["grade_level"])

            st.subheader("Sentence Highlights")
            for sent, score in zip(sentences, ai_scores):
                if score >= 0.7:
                    st.markdown(f":red[{sent}.] *(AI: {score*100:.1f}%)*")
                elif score >= 0.4:
                    st.markdown(f":orange[{sent}.] *(Uncertain: {score*100:.1f}%)*")
                else:
                    st.markdown(f":green[{sent}.] *(Human: {score*100:.1f}%)*")
