import streamlit as st
import torch
import re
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

# Map label index accurately: index 0 is "Fake" (AI) in roberta-base-openai-detector
ai_label_idx = 0
if hasattr(model.config, 'id2label'):
    for idx, label in model.config.id2label.items():
        if 'fake' in str(label).lower():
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
            # 1. Statistical Perplexity & Burstiness
            stats = analytics.calculate_perplexity_and_burstiness(text_input)
            readability = analytics.calculate_readability(text_input)

            # 2. Document Baseline Inference
            full_inputs = tokenizer(text_input, return_tensors="pt", truncation=True, max_length=512)
            with torch.no_grad():
                full_outputs = model(**full_inputs)
                full_probs = torch.softmax(full_outputs.logits, dim=-1)[0]
                doc_ai_prob = full_probs[ai_label_idx].item()

            # 3. Sentence-Level Inference with Context Smoothing
            sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text_input) if len(s.strip()) > 5]
            sentence_results = []
            
            for sent in sentences:
                inputs = tokenizer(sent, return_tensors="pt", truncation=True, max_length=512)
                with torch.no_grad():
                    outputs = model(**inputs)
                    probs = torch.softmax(outputs.logits, dim=-1)[0]
                    raw_sent_ai = probs[ai_label_idx].item()
                
                # Context smoothing: blend sentence score with overall document score
                blended_ai = (raw_sent_ai * 0.6) + (doc_ai_prob * 0.4)
                sentence_results.append((sent, blended_ai))

            # 4. Multi-Signal Composite Calculation
            # AI text exhibits negative burstiness (lack of sentence variation)
            burstiness_penalty = 0.15 if stats["burstiness"] < -0.4 else (0.08 if stats["burstiness"] < -0.2 else 0.0)
            avg_sent_ai = (sum(score for _, score in sentence_results) / len(sentence_results)) if sentence_results else doc_ai_prob
            
            composite_ai_pct = min(100.0, max(0.0, ((avg_sent_ai * 0.55 + doc_ai_prob * 0.30 + burstiness_penalty) * 100)))

            # Display Metrics
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Overall AI Score", f"{composite_ai_pct:.1f}%")
            c2.metric("Perplexity", stats["perplexity"])
            c3.metric("Burstiness", stats["burstiness"])
            c4.metric("Grade Level", readability["grade_level"])

            # Display Highlighting with Proper Percentage Inversion
            st.subheader("Sentence-by-Sentence Breakdown")
            for sent, ai_prob in sentence_results:
                ai_pct = ai_prob * 100
                human_pct = 100.0 - ai_pct
                
                if ai_prob >= 0.65:
                    st.markdown(f":red[{sent}] **(AI Likely: {ai_pct:.1f}%)**")
                elif ai_prob >= 0.40:
                    st.markdown(f":orange[{sent}] **(Uncertain: {ai_pct:.1f}% AI)**")
                else:
                    st.markdown(f":green[{sent}] **(Human Likely: {human_pct:.1f}%)**")
