"""
Plagiarism & AI-Content Detector - Turnitin Originality Report Interface
Run:  uvicorn main:app --reload
Docs: http://127.0.0.1:8000/docs
UI:   http://127.0.0.1:8000/
"""

import asyncio
import io
import os
import re
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import docx
import faiss
import httpx
import numpy as np
import pdfplumber
import torch
import torch.nn as nn
from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from transformers import AutoConfig, AutoModel, AutoTokenizer, PreTrainedModel
from text_analytics import TextAnalyticsEngine
from hybrid_detector import HybridPlagiarismDetector

# Load environment variables (.env file if present)
load_dotenv()

# ---------- Configuration ----------
CORPUS_DIR = Path("corpus")
SIM_THRESHOLD = 0.80  # Cosine similarity above this = suspicious / match
SHINGLE_N = 8  # Word n-gram size for verbatim matching
WINDOW = 3  # Sentences per chunk for local index
SERPER_API_URL = "https://google.serper.dev/search"
SERPER_API_KEY = os.environ.get("SERPER_API_KEY", "")
DEBERTA_MODEL_NAME = "desklib/ai-text-detector-v1.01"

# Run on CPU unless CUDA is available
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Distinct color palette for Turnitin source highlights
SOURCE_PALETTE = [
    {"bg": "rgba(239, 68, 68, 0.22)", "border": "#ef4444", "text": "#991b1b", "badge": "#ef4444"},  # Red
    {"bg": "rgba(59, 130, 246, 0.22)", "border": "#3b82f6", "text": "#1e40af", "badge": "#3b82f6"},  # Blue
    {"bg": "rgba(34, 197, 94, 0.22)", "border": "#22c55e", "text": "#166534", "badge": "#22c55e"},  # Green
    {"bg": "rgba(168, 85, 247, 0.22)", "border": "#a855f7", "text": "#6b21a8", "badge": "#a855f7"},  # Purple
    {"bg": "rgba(245, 158, 11, 0.22)", "border": "#f59e0b", "text": "#92400e", "badge": "#f59e0b"},  # Amber
    {"bg": "rgba(236, 72, 153, 0.22)", "border": "#ec4899", "text": "#9d174d", "badge": "#ec4899"},  # Pink
    {"bg": "rgba(6, 182, 212, 0.22)", "border": "#06b6d4", "text": "#155e75", "badge": "#06b6d4"},  # Cyan
    {"bg": "rgba(99, 102, 241, 0.22)", "border": "#6366f1", "text": "#3730a3", "badge": "#6366f1"},  # Indigo
]

STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are",
    "aren't", "as", "at", "be", "because", "been", "before", "being", "below", "between", "both",
    "but", "by", "can't", "cannot", "could", "couldn't", "did", "didn't", "do", "does", "doesn't",
    "doing", "don't", "down", "during", "each", "few", "for", "from", "further", "had", "hadn't",
    "has", "hasn't", "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here",
    "here's", "hers", "herself", "him", "himself", "his", "how", "how's", "i", "i'd", "i'll",
    "i'm", "i've", "if", "in", "into", "is", "isn't", "it", "it's", "its", "itself", "let's",
    "me", "more", "most", "mustn't", "my", "myself", "no", "nor", "not", "of", "off", "on", "once",
    "only", "or", "other", "ought", "our", "ours", "ourselves", "out", "over", "own", "same",
    "shan't", "she", "she'd", "she'll", "she's", "should", "shouldn't", "so", "some", "such",
    "than", "that", "that's", "the", "their", "theirs", "them", "themselves", "then", "there",
    "there's", "these", "they", "they'd", "they'll", "they're", "they've", "this", "those",
    "through", "to", "too", "under", "until", "up", "very", "was", "wasn't", "we", "we'd", "we'll",
    "we're", "we've", "were", "weren't", "what", "what's", "when", "when's", "where", "where's",
    "which", "while", "who", "who's", "whom", "why", "why's", "with", "won't", "would", "wouldn't",
    "you", "you'd", "you'll", "you're", "you've", "your", "yours", "yourself", "yourselves"
}

SEARCH_CACHE: Dict[str, dict] = {}
JOBS: Dict[str, dict] = {}

embedder: Optional[SentenceTransformer] = None
corpus_chunks: List[dict] = []
index: Optional[faiss.IndexFlatIP] = None
shingle_map: Dict[str, Set[str]] = {}

ai_tokenizer: Optional[AutoTokenizer] = None
ai_model: Optional[PreTrainedModel] = None
hybrid_detector: Optional[HybridPlagiarismDetector] = None
analytics_engine: Optional[TextAnalyticsEngine] = None


def get_analytics_engine() -> Optional[TextAnalyticsEngine]:
    global analytics_engine
    if analytics_engine is None:
        try:
            analytics_engine = TextAnalyticsEngine(model_name="gpt2", device=DEVICE)
        except Exception:
            analytics_engine = None
    return analytics_engine


# ---------- Desklib DeBERTa Model Architecture ----------
class DesklibAIDetectionModel(PreTrainedModel):
    config_class = AutoConfig
    all_tied_weights_keys = {}

    def __init__(self, config):
        super().__init__(config)
        self.model = AutoModel.from_config(config)
        self.classifier = nn.Linear(config.hidden_size, 1)
        self.post_init()

    def forward(self, input_ids, attention_mask=None, labels=None):
        outputs = self.model(input_ids, attention_mask=attention_mask)
        last_hidden_state = outputs[0]

        input_mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        sum_embeddings = torch.sum(last_hidden_state * input_mask_expanded, dim=1)
        sum_mask = torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)
        pooled_output = sum_embeddings / sum_mask

        logits = self.classifier(pooled_output)
        return {"logits": logits}


# ---------- Text Helpers & Turnitin Structural Detection ----------
def split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def make_chunks(text: str, window: int = WINDOW) -> List[str]:
    sents = split_sentences(text)
    if not sents:
        return []
    if len(sents) <= window:
        return [" ".join(sents)]
    return [" ".join(sents[i : i + window]) for i in range(0, len(sents), window)]


def shingles(text: str, n: int = SHINGLE_N) -> Set[str]:
    words = re.findall(r"\w+", text.lower())
    if len(words) < n:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def extract_text_from_bytes(filename: str, data: bytes) -> str:
    name = filename.lower()
    if name.endswith(".pdf"):
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            return "\n".join(page.extract_text() or "" for page in pdf.pages)
    if name.endswith(".docx"):
        d = docx.Document(io.BytesIO(data))
        return "\n".join(p.text for p in d.paragraphs)
    return data.decode("utf-8", errors="ignore")


def detect_quotes_and_bibliography(text: str) -> Tuple[List[Tuple[int, int]], int]:
    """
    Identifies:
    1. Quoted spans: character ranges (start, end) enclosed within quotation marks.
    2. Bibliography start position: character offset where References/Bibliography begins.
    """
    quote_spans: List[Tuple[int, int]] = []
    # Double quotes, smart curly quotes, French guillemets, single quotes
    patterns = [r'"([^"\n]+)"', r'“([^”\n]+)”', r'«([^»\n]+)»', r"'([^'\n]{4,})'"]
    for pat in patterns:
        for m in re.finditer(pat, text):
            quote_spans.append((m.start(), m.end()))

    # Heading for bibliography
    bib_match = re.search(
        r"(?im)^\s*(?:[0-9]+\.?\s*)?(?:references|bibliography|works\s+cited|literature\s+cited)\s*[:\.\-]?\s*$",
        text,
    )
    bib_start = bib_match.start() if bib_match else len(text) + 1
    return quote_spans, bib_start


def pick_most_distinctive_sentences(text: str, top_k: int = 5) -> List[str]:
    sents = split_sentences(text)
    scored: List[tuple[float, str]] = []

    for s in sents:
        words = re.findall(r"[a-zA-Z0-9]+", s.lower())
        if len(words) < 6:
            continue

        content_words = [w for w in words if w not in STOPWORDS and len(w) > 2]
        if not content_words:
            continue

        unique_content = set(content_words)
        avg_len = sum(len(w) for w in content_words) / len(content_words)
        score = len(unique_content) * (1.0 + avg_len * 0.2)
        scored.append((score, s))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [s for _, s in scored[:top_k]]


# ---------- Reference Corpus Indexing ----------
def build_index():
    global index, corpus_chunks, shingle_map
    corpus_chunks, shingle_map = [], {}
    CORPUS_DIR.mkdir(exist_ok=True)

    supported_files = (
        list(CORPUS_DIR.glob("*.txt"))
        + list(CORPUS_DIR.glob("*.pdf"))
        + list(CORPUS_DIR.glob("*.docx"))
    )

    for f in supported_files:
        raw_data = f.read_bytes()
        text = extract_text_from_bytes(f.name, raw_data)
        if not text.strip():
            continue

        for ch in make_chunks(text):
            corpus_chunks.append({"source": f.name, "text": ch})

        for s in shingles(text):
            if s not in shingle_map:
                shingle_map[s] = set()
            shingle_map[s].add(f.name)

    if not corpus_chunks:
        index = None
        if hybrid_detector is not None:
            hybrid_detector.load_reference_corpus([])
        return

    embeddings = embedder.encode(
        [c["text"] for c in corpus_chunks],
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype("float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    if hybrid_detector is not None:
        hybrid_detector.load_reference_corpus(corpus_chunks)


# ---------- FastAPI Lifespan ----------
@asynccontextmanager
async def lifespan(app: FastAPI):
    global embedder, ai_tokenizer, ai_model, hybrid_detector
    embedder = SentenceTransformer("all-MiniLM-L6-v2", device=DEVICE)
    hybrid_detector = HybridPlagiarismDetector(embedder=embedder, device=DEVICE)

    print(f"Loading {DEBERTA_MODEL_NAME} onto {DEVICE}...")
    ai_tokenizer = AutoTokenizer.from_pretrained(DEBERTA_MODEL_NAME)
    ai_model = DesklibAIDetectionModel.from_pretrained(DEBERTA_MODEL_NAME)
    ai_model.to(DEVICE)
    ai_model.eval()
    print("AI detector model loaded successfully.")

    build_index()
    yield


app = FastAPI(title="Plagiarism & AI Content Detector", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------- Plagiarism Engines ----------
def plagiarism_check(text: str) -> dict:
    chunks = make_chunks(text)
    if not chunks or index is None or index.ntotal == 0:
        return {
            "similarity_percent": 0.0,
            "matches": [],
            "note": "Corpus is empty. Place reference files in ./corpus/ and call /reindex.",
        }

    emb = embedder.encode(
        chunks, normalize_embeddings=True, show_progress_bar=False
    ).astype("float32")
    scores, ids = index.search(emb, 1)

    matches = []
    for chunk, score, idx in zip(chunks, scores[:, 0], ids[:, 0]):
        chunk_shingles = shingles(chunk)
        matched_sources = set()
        exact_hits = 0

        for s in chunk_shingles:
            if s in shingle_map:
                exact_hits += 1
                matched_sources.update(shingle_map[s])

        exact = exact_hits > 0
        src = corpus_chunks[idx]

        # Calculate exact 3-gram Jaccard overlap and hybrid score
        chunk_ngrams = HybridPlagiarismDetector.get_ngrams(chunk, n=3)
        doc_ngrams = HybridPlagiarismDetector.get_ngrams(src["text"], n=3)
        jaccard = 0.0
        if chunk_ngrams and doc_ngrams:
            jaccard = len(chunk_ngrams & doc_ngrams) / len(chunk_ngrams | doc_ngrams)
        hybrid_score = (float(score) * 0.7) + (jaccard * 0.3)

        if hybrid_score >= 0.70 or score >= SIM_THRESHOLD or exact or jaccard > 0.35:
            matches.append({
                "text": chunk,
                "source": src["source"],
                "source_text": src["text"],
                "semantic_similarity": round(float(score), 3),
                "exact_ngram_overlap": round(float(jaccard), 3),
                "hybrid_score": round(float(hybrid_score), 3),
                "exact_match": exact or (jaccard > 0.35),
                "matched_sources": list(matched_sources) or [src["source"]],
            })

    sim_pct = round(100.0 * len(matches) / len(chunks), 1) if chunks else 0.0
    return {
        "similarity_percent": sim_pct,
        "matched_chunks_count": len(matches),
        "total_chunks_count": len(chunks),
        "matches": matches,
    }


async def fetch_serper_results(client: httpx.AsyncClient, query_phrase: str) -> List[dict]:
    clean_query = re.sub(r'["\r\n]+', " ", query_phrase).strip()
    words = clean_query.split()

    if len(words) > 20:
        clean_query = " ".join(words[:20])

    cache_key = clean_query.lower()
    if cache_key in SEARCH_CACHE:
        return SEARCH_CACHE[cache_key]

    api_key = os.environ.get("SERPER_API_KEY", SERPER_API_KEY)
    if not api_key:
        return []

    headers = {
        "X-API-KEY": api_key,
        "Content-Type": "application/json",
    }
    payload = {
        "q": f'"{clean_query}"',
        "num": 3,
    }

    try:
        response = await client.post(SERPER_API_URL, json=payload, headers=headers, timeout=10.0)
        if response.status_code == 200:
            data = response.json()
            organic = data.get("organic", [])[:3]
            SEARCH_CACHE[cache_key] = organic
            return organic
        else:
            return []
    except Exception:
        return []


async def web_plagiarism_check(text: str) -> dict:
    api_key = os.environ.get("SERPER_API_KEY", SERPER_API_KEY)
    if not api_key:
        return {
            "status": "skipped",
            "message": "SERPER_API_KEY environment variable is not set. Web search was skipped.",
            "distinctive_sentences": [],
            "matches": [],
        }

    distinctive_sentences = pick_most_distinctive_sentences(text, top_k=5)
    if not distinctive_sentences:
        return {
            "status": "completed",
            "message": "No distinctive sentences met the length requirement for web querying.",
            "distinctive_sentences": [],
            "matches": [],
        }

    matches = []
    cache_hits = 0

    async with httpx.AsyncClient() as client:
        for sentence in distinctive_sentences:
            clean_query = " ".join(re.sub(r'["\r\n]+', " ", sentence).strip().split()[:20]).lower()
            if clean_query in SEARCH_CACHE:
                cache_hits += 1

            results = await fetch_serper_results(client, sentence)
            if not results:
                continue

            sentence_shingles = shingles(sentence)
            sent_emb = embedder.encode(sentence, normalize_embeddings=True, show_progress_bar=False)

            for item in results:
                title = item.get("title", "")
                snippet = item.get("snippet", "")
                link = item.get("link", "")
                combined_result_text = f"{title}. {snippet}".strip()

                result_shingles = shingles(combined_result_text)
                common_shingles = sentence_shingles & result_shingles
                exact = len(common_shingles) > 0

                result_emb = embedder.encode(
                    combined_result_text,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
                cos_sim = float(np.dot(sent_emb, result_emb))

                if cos_sim >= SIM_THRESHOLD or exact:
                    matches.append({
                        "query_sentence": sentence,
                        "title": title,
                        "url": link,
                        "snippet": snippet,
                        "semantic_similarity": round(cos_sim, 3),
                        "exact_match": exact,
                        "shingle_overlap_count": len(common_shingles),
                    })

    return {
        "status": "completed",
        "sentences_queried": len(distinctive_sentences),
        "distinctive_sentences": distinctive_sentences,
        "cache_hits": cache_hits,
        "web_matches_found": len(matches),
        "matches": matches,
    }


# ---------- Desklib DeBERTa AI Detection ----------
def score_sentences_with_sliding_window(sentences: List[str]) -> List[float]:
    n = len(sentences)
    if n == 0 or ai_model is None or ai_tokenizer is None:
        return []

    windows = []
    for i in range(n):
        if n == 1:
            win = [sentences[0]]
        elif n == 2:
            win = sentences[0:2]
        else:
            if i == 0:
                win = sentences[0:3]
            elif i == n - 1:
                win = sentences[n - 3 : n]
            else:
                win = sentences[i - 1 : i + 2]
        windows.append(" ".join(win))

    batch_size = 16
    probabilities: List[float] = []

    for idx in range(0, len(windows), batch_size):
        batch_texts = windows[idx : idx + batch_size]
        encoded = ai_tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=768,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(DEVICE)
        attention_mask = encoded["attention_mask"].to(DEVICE)

        with torch.no_grad():
            outputs = ai_model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs["logits"].view(-1)
            batch_probs = torch.sigmoid(logits).tolist()
            if not isinstance(batch_probs, list):
                batch_probs = [batch_probs]
            probabilities.extend(batch_probs)

    return probabilities


def deberta_ai_check(text: str) -> dict:
    sentences = split_sentences(text)
    if not sentences:
        return {
            "overall_ai_likelihood": 0.0,
            "classification": "Likely Human-Written",
            "breakdown": {
                "human_percent": 0.0,
                "uncertain_percent": 0.0,
                "ai_percent": 0.0,
                "human_count": 0,
                "uncertain_count": 0,
                "ai_count": 0,
                "total_sentences": 0,
            },
            "sentences": [],
        }

    n = len(sentences)
    probs = score_sentences_with_sliding_window(sentences)

    labeled_sentences = []
    human_count = 0
    uncertain_count = 0
    ai_count = 0

    for i, (sent, p) in enumerate(zip(sentences, probs)):
        prob = round(float(p), 4)

        if prob < 0.4:
            label = "human"
            human_count += 1
        elif prob > 0.6:
            label = "AI"
            ai_count += 1
        else:
            label = "uncertain"
            uncertain_count += 1

        labeled_sentences.append({
            "index": i,
            "text": sent,
            "score": round(prob, 3),
            "label": label,
        })

    human_pct = round(100.0 * human_count / n, 1)
    uncertain_pct = round(100.0 * uncertain_count / n, 1)
    ai_pct = round(100.0 * ai_count / n, 1)

    overall_ai_likelihood = round(float(np.mean(probs)), 2)

    return {
        "overall_ai_likelihood": overall_ai_likelihood,
        "classification": (
            "Likely AI-Generated"
            if overall_ai_likelihood > 0.6
            else "Likely Human-Written"
            if overall_ai_likelihood < 0.4
            else "Uncertain / Mixed Content"
        ),
        "breakdown": {
            "human_percent": human_pct,
            "uncertain_percent": uncertain_pct,
            "ai_percent": ai_pct,
            "human_count": human_count,
            "uncertain_count": uncertain_count,
            "ai_count": ai_count,
            "total_sentences": n,
        },
        "sentences": labeled_sentences,
    }


# ---------- Background Processing Pipeline ----------
async def run_analysis_pipeline(
    job_id: str,
    filename: str,
    file_bytes: Optional[bytes],
    raw_text: Optional[str],
):
    try:
        # Stage 1: Extract (10% weight -> cumulative 20%)
        JOBS[job_id]["stage"] = "extract"
        await asyncio.sleep(0.05)

        if file_bytes is not None:
            content = extract_text_from_bytes(filename, file_bytes)
        elif raw_text:
            content = raw_text
        else:
            raise ValueError("No content provided to extract.")

        words = re.findall(r"\w+", content)
        word_count = len(words)
        if word_count < 15:
            raise ValueError(f"Text too short to analyze ({word_count} words). Minimum 15 words required.")

        warning_msg = None
        if word_count < 100:
            warning_msg = f"Text is only {word_count} words. A minimum of 100 words is recommended for reliable AI detection; results for short text may be less definitive."

        # Detect quotes and bibliography
        quote_spans, bib_start_index = detect_quotes_and_bibliography(content)

        JOBS[job_id]["percent"] = 20

        # Stage 2: Local Corpus (20% weight -> cumulative 40%)
        JOBS[job_id]["stage"] = "local corpus"
        await asyncio.sleep(0.05)
        local_plag = plagiarism_check(content)
        JOBS[job_id]["percent"] = 40

        # Stage 3: Web Search (35% weight -> cumulative 75%)
        JOBS[job_id]["stage"] = "web search"
        await asyncio.sleep(0.05)
        web_plag = await web_plagiarism_check(content)
        JOBS[job_id]["percent"] = 75

        # Stage 4: AI Detection (20% weight -> cumulative 95%)
        JOBS[job_id]["stage"] = "AI detection"
        await asyncio.sleep(0.05)
        ai_result = deberta_ai_check(content)
        JOBS[job_id]["percent"] = 95

        # Stage 5: Report Compilation (5% weight -> cumulative 100%)
        JOBS[job_id]["stage"] = "report"
        await asyncio.sleep(0.05)

        # Consolidate and assign Turnitin source numbers (1, 2, 3...)
        source_id_counter = 1
        sources_dict: Dict[str, dict] = {}

        def get_or_create_source(key: str, s_type: str, title: str, url: Optional[str], snippet: str, sim: float, exact: bool) -> int:
            nonlocal source_id_counter
            if key not in sources_dict:
                color_info = SOURCE_PALETTE[(source_id_counter - 1) % len(SOURCE_PALETTE)]
                sources_dict[key] = {
                    "id": source_id_counter,
                    "type": s_type,
                    "title": title,
                    "url": url,
                    "snippet": snippet,
                    "similarity": round(float(sim), 3),
                    "exact_match": exact,
                    "color": color_info["badge"],
                    "bg_color": color_info["bg"],
                    "border_color": color_info["border"],
                    "text_color": color_info["text"],
                    "matched_chunks": [],
                }
                source_id_counter += 1
            return sources_dict[key]["id"]

        # Parse sentences with Turnitin metadata
        all_sentences = split_sentences(content)
        document_sentences = []
        current_char_offset = 0

        for i, s_text in enumerate(all_sentences):
            # Locate position in raw text
            pos = content.find(s_text, current_char_offset)
            if pos == -1:
                pos = content.find(s_text)
            if pos != -1:
                current_char_offset = pos + len(s_text)
                end_pos = pos + len(s_text)
            else:
                pos = current_char_offset
                end_pos = pos + len(s_text)

            # Check quotes & bibliography
            is_quoted = any(start <= pos and end_pos <= end for start, end in quote_spans)
            if not is_quoted:
                is_quoted = bool(re.search(r'["“«].+["”»]', s_text))
            is_bib = pos >= bib_start_index

            s_words = len(re.findall(r"\w+", s_text))

            # Fetch AI score
            ai_data = ai_result["sentences"][i] if i < len(ai_result.get("sentences", [])) else {"score": 0.0, "label": "human"}

            document_sentences.append({
                "index": i,
                "text": s_text,
                "word_count": s_words,
                "is_quoted": is_quoted,
                "is_bibliography": is_bib,
                "ai_score": ai_data.get("score", 0.0),
                "ai_label": ai_data.get("label", "human"),
                "plagiarism_match": None,
            })

        # Map local matches
        for m in local_plag.get("matches", []):
            chunk_txt = m.get("text", "")
            s_id = get_or_create_source(
                key=m.get("source", "Local Corpus"),
                s_type="local",
                title=f"Local Document: {m.get('source')}",
                url=None,
                snippet=m.get("source_text", "")[:140] + "...",
                sim=m.get("semantic_similarity", 0.0),
                exact=m.get("exact_match", False),
            )
            for d in document_sentences:
                if d["text"] in chunk_txt or chunk_txt in d["text"]:
                    if d["plagiarism_match"] is None or d["plagiarism_match"]["similarity"] < m.get("semantic_similarity", 0.0):
                        d["plagiarism_match"] = {
                            "source_id": s_id,
                            "source_title": m.get("source"),
                            "source_url": None,
                            "source_text": m.get("source_text", ""),
                            "similarity": m.get("semantic_similarity", 0.0),
                            "exact_match": m.get("exact_match", False),
                            "word_count": d["word_count"],
                            "is_quoted": d["is_quoted"],
                            "is_bibliography": d["is_bibliography"],
                        }

        # Map web matches
        for wm in web_plag.get("matches", []):
            q_sent = wm.get("query_sentence", "")
            s_id = get_or_create_source(
                key=wm.get("url", "Web Source"),
                s_type="web",
                title=wm.get("title") or wm.get("url"),
                url=wm.get("url"),
                snippet=wm.get("snippet", "")[:140] + "...",
                sim=wm.get("semantic_similarity", 0.0),
                exact=wm.get("exact_match", False),
            )
            for d in document_sentences:
                if d["text"] == q_sent or q_sent in d["text"]:
                    d["plagiarism_match"] = {
                        "source_id": s_id,
                        "source_title": wm.get("title") or wm.get("url"),
                        "source_url": wm.get("url"),
                        "source_text": wm.get("snippet", ""),
                        "similarity": wm.get("semantic_similarity", 0.0),
                        "exact_match": wm.get("exact_match", False),
                        "word_count": d["word_count"],
                        "is_quoted": d["is_quoted"],
                        "is_bibliography": d["is_bibliography"],
                    }

        # Deduplicated sources list sorted by source_id
        matched_sources_list = sorted(list(sources_dict.values()), key=lambda x: x["id"])

        # Compute initial overall similarity percentage
        total_doc_words = sum(d["word_count"] for d in document_sentences) or 1
        plagiarized_words = sum(d["word_count"] for d in document_sentences if d["plagiarism_match"] is not None)
        initial_sim_pct = round(min(100.0, (plagiarized_words / total_doc_words) * 100.0), 1)

        # Compute readability and linguistic statistics
        readability_metrics = TextAnalyticsEngine.calculate_readability(content)

        final_result = {
            "document_title": filename or "Submitted Document",
            "similarity_percent": initial_sim_pct,
            "overall_ai_likelihood": ai_result.get("overall_ai_likelihood", 0.0),
            "ai_classification": ai_result.get("classification", "Likely Human-Written"),
            "ai_breakdown": ai_result.get("breakdown", {}),
            "readability": readability_metrics,
            "matched_sources": matched_sources_list,
            "matched_sources_count": len(matched_sources_list),
            "document_sentences": document_sentences,
            "total_words": word_count,
            "has_bibliography": bib_start_index <= len(content),
            "warning": warning_msg,
            "raw_text": content,
            "disclaimer": "Results are probabilistic indicators for review, not definitive proof.",
        }

        JOBS[job_id]["result"] = final_result
        JOBS[job_id]["percent"] = 100
        JOBS[job_id]["status"] = "completed"

    except Exception as exc:
        JOBS[job_id]["status"] = "failed"
        JOBS[job_id]["error"] = str(exc)


# ---------- API Endpoints ----------
@app.post("/analyze")
async def analyze(
    background_tasks: BackgroundTasks,
    text: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None),
):
    if file is not None:
        filename = file.filename or "uploaded_file"
        file_bytes = await file.read()
        raw_text = None
    elif text and text.strip():
        filename = "pasted_text.txt"
        file_bytes = None
        raw_text = text
    else:
        raise HTTPException(400, "Provide either raw text or an uploaded file (.txt, .pdf, .docx).")

    job_id = str(uuid.uuid4())
    JOBS[job_id] = {
        "job_id": job_id,
        "status": "processing",
        "percent": 10,
        "stage": "upload",
        "result": None,
        "error": None,
    }

    asyncio.create_task(run_analysis_pipeline(job_id, filename, file_bytes, raw_text))

    return {
        "job_id": job_id,
        "percent": 10,
        "stage": "upload",
        "status": "processing",
    }


@app.get("/status/{job_id}")
async def get_status(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job ID not found")

    job = JOBS[job_id]
    return {
        "job_id": job["job_id"],
        "status": job["status"],
        "percent": job["percent"],
        "stage": job["stage"],
        "result": job.get("result"),
        "error": job.get("error"),
    }


@app.post("/reindex")
def reindex():
    build_index()
    return {"status": "success", "chunks_indexed": len(corpus_chunks)}


@app.post("/analytics/readability")
async def analyze_readability(
    text: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None),
):
    """Computes Flesch Reading Ease, Grade Level, and linguistic statistics."""
    if file is not None:
        content = extract_text_from_bytes(file.filename or "uploaded_file", await file.read())
    elif text and text.strip():
        content = text
    else:
        raise HTTPException(400, "Provide either raw text or an uploaded file.")
    return TextAnalyticsEngine.calculate_readability(content)


@app.post("/analytics/plagiarism-hybrid")
async def analyze_plagiarism_hybrid(
    text: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None),
    threshold: float = Form(0.70),
):
    """Dual-engine semantic FAISS vector matching + exact n-gram Jaccard check."""
    if file is not None:
        content = extract_text_from_bytes(file.filename or "uploaded_file", await file.read())
    elif text and text.strip():
        content = text
    else:
        raise HTTPException(400, "Provide either raw text or an uploaded file.")

    if hybrid_detector is None or hybrid_detector.index.ntotal == 0:
        return {
            "overall_plagiarism_score": 0.0,
            "matched_sentences_count": 0,
            "matches": [],
            "note": "Corpus is empty. Place documents in ./corpus/ and call /reindex.",
        }
    return hybrid_detector.detect_plagiarism(content, threshold=threshold)


# ---------- ZeroGPT & Grammarly Style Synchronous API ----------
class AnalysisRequest(BaseModel):
    text: str


@app.post("/api/analyze")
async def api_analyze_text(request: AnalysisRequest):
    """
    Synchronous analysis endpoint:
    Returns ZeroGPT-style AI probability breakdown, Grammarly readability,
    and hybrid FAISS+N-gram plagiarism matching.
    """
    text = request.text.strip()
    if not text:
        return {"error": "Text payload cannot be empty."}

    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]
    if not sentences:
        return {"error": "Text contains no valid sentences."}

    # Sentence-level AI classification
    sentence_results = []
    ai_prob_sum = 0.0

    if ai_model is not None and ai_tokenizer is not None:
        probs = score_sentences_with_sliding_window(sentences)
    else:
        probs = [0.0] * len(sentences)

    for idx, (sent, ai_prob) in enumerate(zip(sentences, probs)):
        ai_prob_sum += ai_prob

        if ai_prob >= 0.70:
            classification = "ai"
        elif ai_prob >= 0.40:
            classification = "uncertain"
        else:
            classification = "human"

        sentence_results.append({
            "text": sent,
            "ai_probability": round(ai_prob * 100, 1),
            "label": classification,
        })

    avg_classifier_score = (ai_prob_sum / len(sentences)) * 100 if sentences else 0.0

    # Readability metrics
    readability = TextAnalyticsEngine.calculate_readability(text)

    # Perplexity & Burstiness signals
    engine = get_analytics_engine()
    if engine is not None:
        stats = engine.calculate_perplexity_and_burstiness(text)
        ppl = stats.get("perplexity", 32.0)
        burst = stats.get("burstiness", 14.0)
    else:
        word_lens = [len(w) for w in re.findall(r'\w+', text)] or [5]
        mean_len = sum(word_lens) / len(word_lens)
        ppl = round(float(25.0 + mean_len * 3.5), 1)
        burst = round(float(np.std(word_lens) * 4.2), 1) if len(word_lens) > 1 else 12.0

    # Perplexity Heuristic Adjustment
    if ppl < 35:
        ensemble_ai_score = min(100.0, avg_classifier_score * 1.15)
    elif ppl > 120:
        ensemble_ai_score = max(0.0, avg_classifier_score * 0.85)
    else:
        ensemble_ai_score = avg_classifier_score

    # Hybrid plagiarism check
    if hybrid_detector is not None:
        plagiarism_results = hybrid_detector.detect_plagiarism(text)
    else:
        plagiarism_results = {
            "overall_plagiarism_score": 0.0,
            "matched_sentences_count": 0,
            "matches": [],
        }

    return {
        "overall_ai_score": round(ensemble_ai_score, 1),
        "perplexity": ppl,
        "burstiness": burst,
        "readability": readability,
        "plagiarism": plagiarism_results,
        "sentence_breakdown": sentence_results,
        "word_count": len(re.findall(r'\b\w+\b', text)),
        "sentence_count": len(sentences),
    }


@app.get("/zerogpt", response_class=HTMLResponse)
async def zerogpt_dashboard():
    """Serves the ZeroGPT & Grammarly style interactive dashboard."""
    templates_path = Path("templates/index.html")
    if templates_path.exists():
        return templates_path.read_text(encoding="utf-8")
    return "<h1>Templates not found</h1>"


# ---------- Built-In Web Dashboard (Turnitin Originality Report) ----------
@app.get("/", response_class=HTMLResponse)
def index_ui():
    return r"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
      <meta charset="UTF-8">
      <title>Originality Report - Plagiarism & AI Inspector</title>
      <script src="https://cdn.tailwindcss.com"></script>
      <script src="https://cdnjs.cloudflare.com/ajax/libs/html2pdf.js/0.10.1/html2pdf.bundle.min.js"></script>
      <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Merriweather:ital,wght@0,300;0,400;0,700;1,300;1,400&display=swap');
        
        body {
          font-family: 'Inter', sans-serif;
        }
        .paper-view {
          font-family: 'Merriweather', Georgia, serif;
        }
        .match-badge {
          display: inline-flex;
          align-items: center;
          justify-content: center;
          font-family: 'Inter', sans-serif;
          font-weight: 700;
          font-size: 10px;
          line-height: 1;
          padding: 2px 5px;
          border-radius: 9999px;
          color: #ffffff;
          margin: 0 2px;
          cursor: pointer;
          user-select: none;
        }
        .highlight-match {
          border-radius: 3px;
          padding: 2px 0;
          cursor: pointer;
          transition: filter 0.15s ease;
        }
        .highlight-match:hover {
          filter: brightness(0.92);
        }
        .source-card {
          transition: all 0.2s ease;
        }
        .source-card:hover {
          transform: translateY(-1px);
        }
        @media print {
          .no-print { display: none !important; }
          .print-full { width: 100% !important; max-width: 100% !important; margin: 0 !important; }
          body { background: #ffffff !important; color: #000000 !important; }
          .paper-view { border: none !important; box-shadow: none !important; padding: 0 !important; }
        }
      </style>
    </head>
    <body class="bg-slate-950 text-slate-100 min-h-screen">

      <!-- Top Navigation & Control Bar -->
      <nav class="sticky top-0 z-40 bg-slate-900/95 backdrop-blur border-b border-slate-800 px-6 py-3.5 no-print shadow-md">
        <div class="max-w-7xl mx-auto flex flex-col md:flex-row md:items-center md:justify-between gap-3">
          <div class="flex items-center space-x-3">
            <span class="w-8 h-8 rounded-lg bg-sky-500 flex items-center justify-center font-black text-slate-950 text-base shadow">T</span>
            <div>
              <h1 class="text-base font-bold text-slate-100 leading-tight">Turnitin Originality Report</h1>
              <p id="navDocTitle" class="text-xs text-slate-400 truncate max-w-xs md:max-w-md">Ready for document submission</p>
            </div>
          </div>

          <!-- Overall Similarity & AI Badges -->
          <div class="flex items-center space-x-3">
            <!-- Similarity Badge -->
            <div class="flex items-center space-x-2 bg-slate-950 px-3.5 py-1.5 rounded-lg border border-slate-800 shadow-inner">
              <span class="text-xs font-semibold text-slate-400 uppercase tracking-wider">Similarity</span>
              <span id="navSimBadge" class="px-2.5 py-0.5 rounded font-black text-sm bg-blue-600 text-white shadow-sm">0%</span>
            </div>

            <!-- AI Writing Badge -->
            <div class="flex items-center space-x-2 bg-slate-950 px-3.5 py-1.5 rounded-lg border border-slate-800 shadow-inner">
              <span class="text-xs font-semibold text-slate-400 uppercase tracking-wider">AI Writing</span>
              <span id="navAiBadge" class="px-2.5 py-0.5 rounded font-black text-sm bg-purple-600 text-white shadow-sm">0%</span>
            </div>

            <!-- PDF Download Button -->
            <button onclick="downloadPdfReport()" id="btnDownloadPdf" class="hidden px-3.5 py-1.5 bg-slate-800 hover:bg-slate-700 text-sky-400 hover:text-sky-300 font-semibold text-xs rounded-lg border border-slate-700 transition flex items-center space-x-1.5 shadow">
              <span>📄</span>
              <span>Download PDF Report</span>
            </button>

            <!-- ZeroGPT Dashboard Switcher -->
            <a href="/zerogpt" class="px-3.5 py-1.5 bg-slate-800 hover:bg-slate-700 text-slate-300 hover:text-white font-semibold text-xs rounded-lg border border-slate-700 transition flex items-center space-x-1.5 shadow">
              <span>⚡</span>
              <span>ZeroGPT View</span>
            </a>
          </div>
        </div>
      </nav>

      <main class="max-w-7xl mx-auto p-4 md:p-6 space-y-6">

        <!-- Submission Section (Upload) -->
        <section id="submissionCard" class="bg-slate-900 p-6 rounded-2xl border border-slate-800 shadow-xl space-y-4 no-print">
          <div class="flex justify-between items-center text-xs text-slate-400">
            <span class="font-semibold text-slate-300">Submit text or document for Turnitin originality & AI inspection:</span>
            <span>Word count: <b id="wordCountLive" class="text-sky-400">0</b> / 100 words min</span>
          </div>

          <textarea id="inputText" rows="5" oninput="updateWordCountLive()" placeholder="Paste research paper, essay, thesis abstract, or literature review here (minimum 100 words recommended)..." class="w-full p-4 bg-slate-950 border border-slate-800 rounded-xl text-slate-200 placeholder-slate-600 focus:outline-none focus:border-sky-500 text-sm leading-relaxed"></textarea>
          
          <div id="liveWarningBanner" class="hidden p-3 bg-amber-950/60 border border-amber-800/80 rounded-xl text-amber-300 text-xs flex items-center space-x-2">
            <span>⚠️</span>
            <span>Text is shorter than 100 words. A minimum of 100 words is recommended for reliable AI detection.</span>
          </div>

          <div class="flex flex-wrap items-center justify-between gap-4">
            <input type="file" id="inputFile" class="text-sm text-slate-400 file:mr-4 file:py-2.5 file:px-4 file:rounded-xl file:border-0 file:text-xs file:font-bold file:bg-slate-800 file:text-sky-400 hover:file:bg-slate-700 cursor-pointer"/>
            <button onclick="submitJob()" id="btnSubmit" class="px-7 py-2.5 bg-sky-500 hover:bg-sky-400 text-slate-950 font-bold text-sm rounded-xl shadow-lg transition">Generate Report</button>
          </div>
        </section>

        <!-- Progress Indicators (Unchanged flow) -->
        <section id="progressSection" class="hidden bg-slate-900 p-6 rounded-2xl border border-slate-800 space-y-4 shadow-xl no-print">
          <h2 class="text-xs font-bold uppercase tracking-wider text-slate-400">Generating Originality Report</h2>
          
          <div class="space-y-1">
            <div class="flex justify-between text-xs">
              <span class="text-slate-400">Uploading Document</span>
              <span id="uploadPercent" class="font-bold text-sky-400">0%</span>
            </div>
            <div class="w-full bg-slate-950 rounded-full h-2.5 overflow-hidden">
              <div id="uploadBar" class="bg-sky-500 h-2.5 rounded-full transition-all duration-200" style="width: 0%"></div>
            </div>
          </div>

          <div class="space-y-1 pt-2">
            <div class="flex justify-between text-xs">
              <span class="text-slate-400 flex items-center space-x-2">
                <span>Current Stage:</span>
                <span id="stageBadge" class="px-2 py-0.5 rounded bg-sky-950 text-sky-400 font-semibold uppercase text-[11px] border border-sky-800">waiting</span>
              </span>
              <span id="processingPercent" class="font-bold text-emerald-400">0%</span>
            </div>
            <div class="w-full bg-slate-950 rounded-full h-3 overflow-hidden">
              <div id="processingBar" class="bg-gradient-to-r from-sky-500 via-indigo-500 to-emerald-400 h-3 rounded-full transition-all duration-300" style="width: 0%"></div>
            </div>
          </div>
        </section>

        <!-- Main Originality Report Viewport -->
        <section id="resultsViewport" class="hidden space-y-6">
          
          <!-- Filters & Exclusions Control Toolbar -->
          <div class="bg-slate-900 p-4 rounded-xl border border-slate-800 flex flex-wrap items-center justify-between gap-4 no-print shadow-md">
            <div class="flex flex-wrap items-center gap-6">
              <span class="text-xs font-bold text-slate-300 uppercase tracking-wider flex items-center space-x-1">
                <span>⚙️</span>
                <span>Filters & Exclusions:</span>
              </span>

              <!-- Exclude Quotes Toggle -->
              <label class="flex items-center space-x-2 cursor-pointer text-xs font-medium text-slate-300 select-none">
                <input type="checkbox" id="chkExcludeQuotes" onchange="recalculateFilters()" class="w-4 h-4 rounded text-sky-500 bg-slate-950 border-slate-700 focus:ring-0 cursor-pointer">
                <span>Exclude Quotes</span>
                <span id="badgeQuotesFound" class="hidden text-[10px] bg-slate-800 px-1.5 py-0.5 rounded text-slate-400">detected</span>
              </label>

              <!-- Exclude Bibliography Toggle -->
              <label class="flex items-center space-x-2 cursor-pointer text-xs font-medium text-slate-300 select-none">
                <input type="checkbox" id="chkExcludeBib" onchange="recalculateFilters()" class="w-4 h-4 rounded text-sky-500 bg-slate-950 border-slate-700 focus:ring-0 cursor-pointer">
                <span>Exclude Bibliography</span>
                <span id="badgeBibFound" class="hidden text-[10px] bg-slate-800 px-1.5 py-0.5 rounded text-slate-400">detected</span>
              </label>

              <!-- Exclude Matches Shorter Than N Words Slider -->
              <div class="flex items-center space-x-3 text-xs text-slate-300">
                <span>Exclude matches &lt; <b id="sliderValLabel" class="text-sky-400 font-bold">8</b> words</span>
                <input type="range" id="sliderMinWords" min="1" max="30" value="8" oninput="updateSliderLabel(this.value)" onchange="recalculateFilters()" class="w-28 accent-sky-500 cursor-pointer"/>
              </div>
            </div>

            <!-- View Modes -->
            <div class="flex items-center space-x-1.5 bg-slate-950 p-1 rounded-lg border border-slate-800 text-xs font-semibold">
              <button onclick="setViewMode('similarity')" id="btnViewSim" class="px-3 py-1 rounded bg-sky-600 text-white shadow-sm">Similarity</button>
              <button onclick="setViewMode('ai')" id="btnViewAi" class="px-3 py-1 rounded text-slate-400 hover:text-slate-200">AI Writing</button>
              <button onclick="setViewMode('combined')" id="btnViewBoth" class="px-3 py-1 rounded text-slate-400 hover:text-slate-200">Combined</button>
            </div>
          </div>

          <!-- Two-Column Turnitin Layout: Left Paper View + Right Sources Sidebar -->
          <div id="pdfExportContainer" class="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            
            <!-- Left / Document Paper Container (8 cols) -->
            <div class="lg:col-span-8 space-y-4">
              
              <!-- Paper Sheet -->
              <div class="bg-white text-slate-900 shadow-2xl rounded-xl p-8 md:p-12 border border-slate-200 min-h-[700px] paper-view relative">
                
                <!-- Report Paper Header -->
                <div class="border-b border-slate-200 pb-5 mb-8 flex justify-between items-start">
                  <div>
                    <span class="text-[11px] font-bold uppercase tracking-widest text-slate-400">Originality Report</span>
                    <h2 id="reportPaperTitle" class="text-2xl font-black text-slate-900 mt-0.5">Submitted Paper</h2>
                    <p id="reportPaperMeta" class="text-xs text-slate-500 mt-1">Word Count: 0 | Character Count: 0</p>
                    
                    <!-- Readability & Text Analytics Badges -->
                    <div id="readabilityBadgeBar" class="hidden mt-3.5 flex flex-wrap gap-2 text-[11px] font-sans">
                      <span class="inline-flex items-center px-2.5 py-1 rounded-md bg-slate-100 text-slate-800 border border-slate-200">
                        <span class="mr-1.5">📖</span><b class="mr-1">Reading Ease:</b> <span id="metaReadingEase" class="font-bold text-sky-700">--</span> <span id="metaReadingDesc" class="ml-1 text-[10px] text-slate-500"></span>
                      </span>
                      <span class="inline-flex items-center px-2.5 py-1 rounded-md bg-slate-100 text-slate-800 border border-slate-200">
                        <span class="mr-1.5">🎓</span><b class="mr-1">Grade Level:</b> <span id="metaGradeLevel" class="font-bold text-indigo-700">--</span>
                      </span>
                      <span class="inline-flex items-center px-2.5 py-1 rounded-md bg-slate-100 text-slate-800 border border-slate-200">
                        <span class="mr-1.5">📏</span><b class="mr-1">Avg Sentence:</b> <span id="metaAvgSentence" class="font-bold text-emerald-700">--</span> words
                      </span>
                      <span class="inline-flex items-center px-2.5 py-1 rounded-md bg-slate-100 text-slate-800 border border-slate-200">
                        <span class="mr-1.5">💎</span><b class="mr-1">Vocab Richness:</b> <span id="metaVocabRichness" class="font-bold text-purple-700">--</span>%
                      </span>
                    </div>
                  </div>
                  <div class="text-right flex flex-col items-end">
                    <span class="text-[10px] font-bold uppercase tracking-wider text-slate-400">Similarity Index</span>
                    <span id="paperSimScore" class="px-3 py-1 rounded-md text-xl font-black text-white bg-blue-600 mt-1 shadow-sm">0%</span>
                  </div>
                </div>

                <!-- Short Text Warning in Paper -->
                <div id="paperWarningBox" class="hidden mb-6 p-3 bg-amber-50 border border-amber-200 rounded-lg text-amber-800 text-xs flex items-center space-x-2">
                  <span>⚠️</span>
                  <span id="paperWarningText"></span>
                </div>

                <!-- Document Text Stream with Turnitin Highlights -->
                <div id="documentTextContainer" class="text-base text-slate-800 leading-relaxed space-y-4"></div>

              </div>
            </div>

            <!-- Right / Sources Panel (4 cols) -->
            <div class="lg:col-span-4 space-y-4 sticky top-20 no-print">
              <div class="bg-slate-900 p-5 rounded-2xl border border-slate-800 shadow-xl space-y-4">
                
                <div class="flex items-center justify-between border-b border-slate-800 pb-3">
                  <h3 class="text-sm font-bold text-slate-100 uppercase tracking-wider">Match Overview</h3>
                  <span id="sourcesCounterBadge" class="text-xs font-semibold px-2 py-0.5 rounded-full bg-slate-800 text-sky-400 border border-slate-700">0 Sources</span>
                </div>

                <div id="sourcesListPanel" class="space-y-3 max-h-[620px] overflow-y-auto pr-1"></div>
              </div>
            </div>

          </div>
        </section>

      </main>

      <!-- Side-by-Side Comparison Modal -->
      <div id="sideBySideModal" class="hidden fixed inset-0 z-50 bg-slate-950/80 backdrop-blur-sm flex items-center justify-center p-4 no-print">
        <div class="bg-slate-900 border border-slate-800 rounded-2xl shadow-2xl max-w-4xl w-full max-h-[90vh] flex flex-col overflow-hidden">
          
          <!-- Modal Header -->
          <div class="p-5 border-b border-slate-800 flex items-center justify-between bg-slate-950">
            <div class="flex items-center space-x-3 truncate">
              <span id="modalSourceBadge" class="match-badge w-6 h-6 text-xs">1</span>
              <div>
                <h4 id="modalSourceTitle" class="text-sm font-bold text-slate-100 truncate">Source Comparison</h4>
                <a id="modalSourceLink" href="#" target="_blank" class="text-xs text-sky-400 hover:underline flex items-center space-x-1 truncate">
                  <span id="modalSourceUrlText">View Original Web Page</span>
                  <span>↗</span>
                </a>
              </div>
            </div>
            <button onclick="closeSideBySide()" class="text-slate-400 hover:text-slate-200 text-2xl font-bold p-1 leading-none">&times;</button>
          </div>

          <!-- Modal Body: Two Columns -->
          <div class="grid grid-cols-1 md:grid-cols-2 divide-y md:divide-y-0 md:divide-x divide-slate-800 p-6 overflow-y-auto text-sm leading-relaxed">
            
            <!-- Left: Submitted Text -->
            <div class="space-y-2 pr-0 md:pr-4">
              <span class="text-xs font-bold uppercase tracking-wider text-slate-400">Submitted Document Passage</span>
              <div id="modalSubmittedText" class="p-4 bg-slate-950 rounded-xl border border-slate-800 text-slate-200"></div>
            </div>

            <!-- Right: Original Source Text -->
            <div class="space-y-2 pt-4 md:pt-0 pl-0 md:pl-4">
              <span class="text-xs font-bold uppercase tracking-wider text-rose-400">Matched Source Excerpt</span>
              <div id="modalSourceSnippet" class="p-4 bg-slate-950 rounded-xl border border-slate-800 text-slate-200"></div>
            </div>

          </div>

          <!-- Modal Footer -->
          <div class="p-4 border-t border-slate-800 bg-slate-950 flex justify-end">
            <button onclick="closeSideBySide()" class="px-5 py-2 bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-semibold rounded-lg">Close</button>
          </div>

        </div>
      </div>

      <script>
        let pollTimer = null;
        let reportData = null;
        let activeViewMode = 'similarity'; // 'similarity' | 'ai' | 'combined'

        function updateWordCountLive() {
          const text = document.getElementById('inputText').value.trim();
          const words = text ? text.split(/\s+/).length : 0;
          document.getElementById('wordCountLive').innerText = words;
          
          const banner = document.getElementById('liveWarningBanner');
          if (words > 0 && words < 100) {
            banner.classList.remove('hidden');
          } else {
            banner.classList.add('hidden');
          }
        }

        function submitJob() {
          const btn = document.getElementById('btnSubmit');
          const text = document.getElementById('inputText').value;
          const fileInput = document.getElementById('inputFile');

          const formData = new FormData();
          if (fileInput.files[0]) {
            formData.append('file', fileInput.files[0]);
          } else if (text.trim()) {
            formData.append('text', text);
          } else {
            alert('Please paste text or select a file to analyze.');
            return;
          }

          btn.disabled = true;
          document.getElementById('progressSection').classList.remove('hidden');
          document.getElementById('resultsViewport').classList.add('hidden');
          document.getElementById('btnDownloadPdf').classList.add('hidden');
          document.getElementById('uploadBar').style.width = '0%';
          document.getElementById('uploadPercent').innerText = '0%';
          document.getElementById('processingBar').style.width = '0%';
          document.getElementById('processingPercent').innerText = '0%';
          document.getElementById('stageBadge').innerText = 'uploading';

          const xhr = new XMLHttpRequest();
          xhr.open('POST', '/analyze', true);

          xhr.upload.onprogress = function(e) {
            if (e.lengthComputable) {
              const pct = Math.round((e.loaded / e.total) * 100);
              document.getElementById('uploadBar').style.width = pct + '%';
              document.getElementById('uploadPercent').innerText = pct + '%';
            }
          };

          xhr.onload = function() {
            if (xhr.status >= 200 && xhr.status < 300) {
              const res = JSON.parse(xhr.responseText);
              document.getElementById('uploadBar').style.width = '100%';
              document.getElementById('uploadPercent').innerText = '100%';
              startPollingStatus(res.job_id);
            } else {
              btn.disabled = false;
              let errText = 'Submission failed';
              try { errText = JSON.parse(xhr.responseText).detail || errText; } catch (_) {}
              alert('Error: ' + errText);
            }
          };

          xhr.onerror = function() {
            btn.disabled = false;
            alert('Network error during upload.');
          };

          xhr.send(formData);
        }

        function startPollingStatus(jobId) {
          if (pollTimer) clearInterval(pollTimer);

          pollTimer = setInterval(async () => {
            try {
              const res = await fetch(`/status/${jobId}`);
              if (!res.ok) throw new Error('Status check failed');
              const data = await res.json();

              document.getElementById('processingBar').style.width = data.percent + '%';
              document.getElementById('processingPercent').innerText = data.percent + '%';
              document.getElementById('stageBadge').innerText = data.stage;

              if (data.status === 'completed') {
                clearInterval(pollTimer);
                document.getElementById('btnSubmit').disabled = false;
                document.getElementById('progressSection').classList.add('hidden');
                renderTurnitinReport(data.result);
              } else if (data.status === 'failed') {
                clearInterval(pollTimer);
                document.getElementById('btnSubmit').disabled = false;
                alert('Analysis failed: ' + (data.error || 'Unknown error'));
              }
            } catch (err) {
              clearInterval(pollTimer);
              document.getElementById('btnSubmit').disabled = false;
              console.error(err);
            }
          }, 400);
        }

        function getTurnitinColorClass(pct) {
          if (pct === 0) return { bg: 'bg-blue-600', text: 'text-white' };
          if (pct < 25) return { bg: 'bg-emerald-600', text: 'text-white' };
          if (pct < 50) return { bg: 'bg-amber-500', text: 'text-slate-900' };
          if (pct < 75) return { bg: 'bg-orange-600', text: 'text-white' };
          return { bg: 'bg-rose-600', text: 'text-white' };
        }

        function renderTurnitinReport(data) {
          reportData = data;
          document.getElementById('resultsViewport').classList.remove('hidden');
          document.getElementById('btnDownloadPdf').classList.remove('hidden');

          // Header titles
          document.getElementById('navDocTitle').innerText = data.document_title;
          document.getElementById('reportPaperTitle').innerText = data.document_title;
          document.getElementById('reportPaperMeta').innerText = `Word Count: ${data.total_words} | Generated via Turnitin-Style Dual Engine`;

          // AI Writing Badge
          const aiPct = Math.round(data.overall_ai_likelihood * 100);
          document.getElementById('navAiBadge').innerText = aiPct + '%';

          // Readability & Text Analytics
          if (data.readability) {
            document.getElementById('readabilityBadgeBar').classList.remove('hidden');
            document.getElementById('metaReadingEase').innerText = data.readability.reading_ease;
            document.getElementById('metaReadingDesc').innerText = `(${data.readability.reading_ease_desc || ''})`;
            document.getElementById('metaGradeLevel').innerText = `Grade ${data.readability.grade_level}`;
            document.getElementById('metaAvgSentence').innerText = data.readability.avg_sentence_length;
            document.getElementById('metaVocabRichness').innerText = data.readability.vocabulary_richness;
          } else {
            document.getElementById('readabilityBadgeBar').classList.add('hidden');
          }

          // Bibliography / Quotes detected badges
          if (data.has_bibliography) {
            document.getElementById('badgeBibFound').classList.remove('hidden');
          }
          const hasQuotes = data.document_sentences.some(s => s.is_quoted);
          if (hasQuotes) {
            document.getElementById('badgeQuotesFound').classList.remove('hidden');
          }

          // Warnings
          if (data.warning) {
            document.getElementById('paperWarningBox').classList.remove('hidden');
            document.getElementById('paperWarningText').innerText = data.warning;
          } else {
            document.getElementById('paperWarningBox').classList.add('hidden');
          }

          recalculateFilters();
        }

        function updateSliderLabel(val) {
          document.getElementById('sliderValLabel').innerText = val;
        }

        function recalculateFilters() {
          if (!reportData) return;

          const excludeQuotes = document.getElementById('chkExcludeQuotes').checked;
          const excludeBib = document.getElementById('chkExcludeBib').checked;
          const minWords = parseInt(document.getElementById('sliderMinWords').value, 10);

          let effectiveDocWords = 0;
          let activePlagiarizedWords = 0;
          const activeSourceIds = new Set();

          // Evaluate each sentence against filter conditions
          const renderedSentences = reportData.document_sentences.map(s => {
            const copy = { ...s };

            // If bibliography is excluded, and sentence is in bib:
            if (excludeBib && copy.is_bibliography) {
              copy.is_excluded = true;
              return copy;
            }

            effectiveDocWords += copy.word_count;

            if (copy.plagiarism_match) {
              const m = copy.plagiarism_match;
              let isExcluded = false;

              if (excludeQuotes && copy.is_quoted) isExcluded = true;
              if (m.word_count < minWords) isExcluded = true;

              if (!isExcluded) {
                copy.active_match = true;
                activePlagiarizedWords += copy.word_count;
                activeSourceIds.add(m.source_id);
              } else {
                copy.active_match = false;
              }
            }

            return copy;
          });

          // Calculate recomputed similarity
          let simPct = 0;
          if (effectiveDocWords > 0) {
            simPct = Math.min(100, Math.round((activePlagiarizedWords / effectiveDocWords) * 100));
          }

          // Update header badges with Turnitin color scale
          const color = getTurnitinColorClass(simPct);
          const navBadge = document.getElementById('navSimBadge');
          navBadge.className = `px-2.5 py-0.5 rounded font-black text-sm ${color.bg} ${color.text} shadow-sm`;
          navBadge.innerText = simPct + '%';

          const paperBadge = document.getElementById('paperSimScore');
          paperBadge.className = `px-3 py-1 rounded-md text-xl font-black ${color.bg} ${color.text} mt-1 shadow-sm`;
          paperBadge.innerText = simPct + '%';

          // Update Document Text
          renderDocumentText(renderedSentences);

          // Update Sources Panel
          renderSourcesPanel(reportData.matched_sources, activeSourceIds);
        }

        function setViewMode(mode) {
          activeViewMode = mode;
          document.getElementById('btnViewSim').className = mode === 'similarity' ? 'px-3 py-1 rounded bg-sky-600 text-white shadow-sm' : 'px-3 py-1 rounded text-slate-400 hover:text-slate-200';
          document.getElementById('btnViewAi').className = mode === 'ai' ? 'px-3 py-1 rounded bg-purple-600 text-white shadow-sm' : 'px-3 py-1 rounded text-slate-400 hover:text-slate-200';
          document.getElementById('btnViewBoth').className = mode === 'combined' ? 'px-3 py-1 rounded bg-indigo-600 text-white shadow-sm' : 'px-3 py-1 rounded text-slate-400 hover:text-slate-200';
          recalculateFilters();
        }

        function renderDocumentText(sentences) {
          const container = document.getElementById('documentTextContainer');
          container.innerHTML = '';

          sentences.forEach(s => {
            const span = document.createElement('span');
            span.dataset.index = s.index;

            if (s.is_excluded) {
              // Excluded bibliography section
              span.className = 'text-slate-400 italic';
              span.innerText = s.text + ' ';
              container.appendChild(span);
              return;
            }

            if (activeViewMode === 'similarity' || activeViewMode === 'combined') {
              if (s.active_match && s.plagiarism_match) {
                const sId = s.plagiarism_match.source_id;
                const source = reportData.matched_sources.find(src => src.id === sId);
                const badgeColor = source ? source.color : '#ef4444';
                const bgColor = source ? source.bg_color : 'rgba(239, 68, 68, 0.2)';

                span.className = 'highlight-match';
                span.style.backgroundColor = bgColor;
                span.style.borderBottom = `2px solid ${badgeColor}`;

                span.innerHTML = `${s.text} <span class="match-badge" style="background-color: ${badgeColor};" onclick="openSideBySide(${sId}, ${s.index})">${sId}</span> `;
                container.appendChild(span);
                return;
              }
            }

            if (activeViewMode === 'ai' || activeViewMode === 'combined') {
              if (s.ai_label === 'AI') {
                span.style.backgroundColor = 'rgba(244, 63, 94, 0.20)';
                span.style.borderBottom = '2px solid #f43f5e';
              } else if (s.ai_label === 'uncertain') {
                span.style.backgroundColor = 'rgba(245, 158, 11, 0.20)';
                span.style.borderBottom = '2px solid #f59e0b';
              }
            }

            span.innerText = s.text + ' ';
            container.appendChild(span);
          });
        }

        function renderSourcesPanel(sources, activeSourceIds) {
          const container = document.getElementById('sourcesListPanel');
          container.innerHTML = '';

          const activeCount = sources.filter(s => activeSourceIds.has(s.id)).length;
          document.getElementById('sourcesCounterBadge').innerText = `${activeCount} Active / ${sources.length} Total`;

          if (sources.length === 0) {
            container.innerHTML = '<p class="text-xs text-slate-500 italic p-3">No matching sources detected.</p>';
            return;
          }

          sources.forEach(src => {
            const isActive = activeSourceIds.has(src.id);
            const card = document.createElement('div');
            card.className = `p-3.5 rounded-xl border source-card cursor-pointer ${isActive ? 'bg-slate-950 border-slate-800' : 'bg-slate-950/40 border-slate-800/40 opacity-40'}`;

            let urlDisplay = '';
            if (src.type === 'web' && src.url) {
              urlDisplay = `<a href="${src.url}" target="_blank" onclick="event.stopPropagation()" class="text-sky-400 hover:underline flex items-center space-x-1 truncate mt-0.5 text-[11px]">
                <span class="truncate">${src.url}</span>
                <span>↗</span>
              </a>`;
            } else {
              urlDisplay = `<span class="text-amber-400 text-[11px] font-medium block truncate mt-0.5">Local Reference File</span>`;
            }

            card.innerHTML = `
              <div class="flex items-start justify-between gap-2">
                <div class="flex items-center space-x-2 truncate">
                  <span class="match-badge w-5 h-5 text-[10px]" style="background-color: ${src.color};">${src.id}</span>
                  <span class="text-xs font-bold text-slate-200 truncate">${src.title}</span>
                </div>
                <span class="text-xs font-black ${src.exact_match ? 'text-rose-400' : 'text-slate-300'} whitespace-nowrap">
                  ${Math.round(src.similarity * 100)}%
                </span>
              </div>
              ${urlDisplay}
              <p class="text-[11px] text-slate-400 mt-2 line-clamp-2 italic">${src.snippet}</p>
              <div class="mt-2.5 pt-2 border-t border-slate-800/80 flex justify-between items-center text-[10px]">
                <span class="text-slate-500">${isActive ? 'Active match' : 'Excluded by filter'}</span>
                <button class="text-sky-400 font-bold hover:underline" onclick="openSideBySide(${src.id})">Compare Side-by-Side &rarr;</button>
              </div>
            `;

            card.onclick = () => openSideBySide(src.id);
            container.appendChild(card);
          });
        }

        function openSideBySide(sourceId, sentenceIndex = null) {
          if (!reportData) return;
          const source = reportData.matched_sources.find(s => s.id === sourceId);
          if (!source) return;

          const modal = document.getElementById('sideBySideModal');
          const badge = document.getElementById('modalSourceBadge');
          badge.innerText = source.id;
          badge.style.backgroundColor = source.color;

          document.getElementById('modalSourceTitle').innerText = source.title;

          const linkEl = document.getElementById('modalSourceLink');
          if (source.type === 'web' && source.url) {
            linkEl.href = source.url;
            linkEl.classList.remove('hidden');
            document.getElementById('modalSourceUrlText').innerText = source.url;
          } else {
            linkEl.classList.add('hidden');
          }

          // Find submitted sentence matched to this source
          let submittedTxt = '';
          if (sentenceIndex !== null && reportData.document_sentences[sentenceIndex]) {
            submittedTxt = reportData.document_sentences[sentenceIndex].text;
          } else {
            const found = reportData.document_sentences.find(s => s.plagiarism_match && s.plagiarism_match.source_id === sourceId);
            submittedTxt = found ? found.text : 'Matched passage in submitted document.';
          }

          document.getElementById('modalSubmittedText').innerHTML = `<span style="background-color: ${source.bg_color}; border-bottom: 2px solid ${source.color};" class="px-1 py-0.5 rounded">${submittedTxt}</span>`;
          document.getElementById('modalSourceSnippet').innerHTML = `<span style="background-color: ${source.bg_color}; border-bottom: 2px solid ${source.color};" class="px-1 py-0.5 rounded">${source.snippet}</span>`;

          modal.classList.remove('hidden');
        }

        function closeSideBySide() {
          document.getElementById('sideBySideModal').classList.add('hidden');
        }

        function downloadPdfReport() {
          const element = document.getElementById('pdfExportContainer');
          const opt = {
            margin: [10, 10, 10, 10],
            filename: `Turnitin_Originality_Report_${reportData ? reportData.document_title.replace(/\s+/g, '_') : 'document'}.pdf`,
            image: { type: 'jpeg', quality: 0.98 },
            html2canvas: { scale: 2, useCORS: true, logging: false },
            jsPDF: { unit: 'mm', format: 'a4', orientation: 'portrait' }
          };

          // Fallback to print if html2pdf fails or is unavailable
          if (typeof html2pdf !== 'undefined') {
            html2pdf().set(opt).from(element).save();
          } else {
            window.print();
          }
        }
      </script>
    </body>
    </html>
    """
