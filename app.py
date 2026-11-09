import streamlit as st
import torch
import re
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from analytics import TextAnalyticsEngine
from plagiarism_detector import HybridPlagiarismDetector

st.set_page_config(page_title="AI & Plagiarism Detector Suite", layout="wide")

# Google Search Console Verification Tag
st.markdown('<meta name="google-site-verification" content="PASTE_YOUR_ACTUAL_GOOGLE_KEY_HERE" />', unsafe_allow_html=True)

MODEL_NAME = "openai-community/roberta-base-openai-detector"

@st.cache_resource
def load_engine():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    model.eval()
    analytics = TextAnalyticsEngine(model_name="gpt2")
    plagiarism = HybridPlagiarismDetector()
    
    # Pre-load sample reference corpus into FAISS vector index
    plagiarism.load_reference_corpus([
        {"source": "Academic Paper #104", "text": "Artificial intelligence has transformed the landscape of content creation by generating human-like text efficiently."},
        {"source": "Tech News Article", "text": "Machine learning models analyze vast datasets to understand context, grammar, and style, enabling them to produce coherent articles."}
    ])
    return tokenizer, model, analytics, plagiarism

tokenizer, model, analytics, plagiarism = load_engine()

ai_label_idx = 0
if hasattr(model.config, 'id2label'):
    for idx, label in model.config.id2label.items():
        if 'fake' in str(label).lower():
            ai_label_idx = idx
            break

st.title("AI Detection & Plagiarism Suite")
st.caption("ZeroGPT & Grammarly Inspired Multi-Signal Analytics Engine")

tab1, tab2 = st.tabs(["🤖 AI Detector", "🔍 Plagiarism Checker"])

with tab1:
    text_input = st.text_area("Paste text to analyze (100+ words recommended):", height=200, key="ai_input")

    if st.button("Analyze AI Probability", type="primary"):
        if not text_input.strip():
            st.warning("Please paste text first.")
        else:
            with st.spinner("Analyzing text with PyTorch & GPT-2..."):
                stats = analytics.calculate_perplexity_and_burstiness(text_input)
                readability = analytics.calculate_readability(text_input)

                full_inputs = tokenizer(text_input, return_tensors="pt", truncation=True, max_length=512)
                with torch.no_grad():
                    full_outputs = model(**full_inputs)
                    full_probs = torch.softmax(full_outputs.logits, dim=-1)[0]
                    doc_ai_prob = full_probs[ai_label_idx].item()

                sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text_input) if len(s.strip()) > 5]
                sentence_results = []
                
                for sent in sentences:
                    inputs = tokenizer(sent, return_tensors="pt", truncation=True, max_length=512)
                    with torch.no_grad():
                        outputs = model(**inputs)
                        probs = torch.softmax(outputs.logits, dim=-1)[0]
                        raw_sent_ai = probs[ai_label_idx].item()
                    
                    blended_ai = (raw_sent_ai * 0.6) + (doc_ai_prob * 0.4)
                    sentence_results.append((sent, blended_ai))

                burstiness_penalty = 0.15 if stats["burstiness"] < -0.4 else (0.08 if stats["burstiness"] < -0.2 else 0.0)
                avg_sent_ai = (sum(score for _, score in sentence_results) / len(sentence_results)) if sentence_results else doc_ai_prob
                composite_ai_pct = min(100.0, max(0.0, ((avg_sent_ai * 0.55 + doc_ai_prob * 0.30 + burstiness_penalty) * 100)))

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Overall AI Score", f"{composite_ai_pct:.1f}%")
                c2.metric("Perplexity", stats["perplexity"])
                c3.metric("Burstiness", stats["burstiness"])
                c4.metric("Grade Level", readability["grade_level"])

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

with tab2:
    plag_text = st.text_area("Paste text to check against corpus:", height=200, key="plag_input")
    if st.button("Check Plagiarism", type="secondary"):
        if not plag_text.strip():
            st.warning("Please paste text first.")
        else:
            with st.spinner("Searching FAISS vector index & computing N-gram overlap..."):
                results = plagiarism.detect_plagiarism(plag_text)
                
                col1, col2 = st.columns(2)
                col1.metric("Plagiarism Similarity Score", f"{results['overall_plagiarism_score']}%")
                col2.metric("Matches Found", results['matched_sentences_count'])
                
                if results["matches"]:
                    st.subheader("Detected Matches")
                    for match in results["matches"]:
                        st.write(f"**Sentence:** *\"{match['sentence']}\"*")
                        st.write(f"- **Matched Source:** {match['matched_source']}")
                        st.write(f"- **Vector Similarity:** {match['similarity_score']}%")
                        st.write(f"- **Exact N-gram Overlap:** {match['exact_ngram_overlap']}%")
                        st.divider()
                else:
                    st.success("No plagiarism detected against indexed corpus.")
