import re
from typing import List, Dict, Any
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

class HybridPlagiarismDetector:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """Initializes SentenceTransformer vector model and FAISS vector index."""
        self.embedder = SentenceTransformer(model_name)
        self.dimension = self.embedder.get_sentence_embedding_dimension()
        self.index = faiss.IndexFlatIP(self.dimension)
        self.corpus_passages: List[Dict[str, str]] = []

    def load_reference_corpus(self, documents: List[Dict[str, str]]):
        """Loads reference corpus documents into FAISS index."""
        self.corpus_passages = documents
        if not documents:
            return

        texts = [doc["text"] for doc in documents]
        embeddings = self.embedder.encode(texts, normalize_embeddings=True)
        self.index.reset()
        self.index.add(np.array(embeddings).astype('float32'))

    @staticmethod
    def get_ngrams(text: str, n: int = 4) -> set:
        """Extracts character or word n-grams for exact matching."""
        words = re.findall(r'\w+', text.lower())
        return set(" ".join(words[i:i+n]) for i in range(len(words)-n+1))

    def detect_plagiarism(self, text: str, threshold: float = 0.70) -> Dict[str, Any]:
        """Performs semantic vector matching and exact n-gram overlap check."""
        sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if len(s.strip()) > 10]
        if not sentences or self.index.ntotal == 0:
            return {"overall_plagiarism_score": 0.0, "matches": []}

        sent_embeddings = self.embedder.encode(sentences, normalize_embeddings=True)
        scores, indices = self.index.search(np.array(sent_embeddings).astype('float32'), k=1)

        matches = []
        plagiarized_count = 0

        for idx, sentence in enumerate(sentences):
            similarity = float(scores[idx][0])
            matched_corpus_idx = int(indices[idx][0])
            matched_doc = self.corpus_passages[matched_corpus_idx] if matched_corpus_idx < len(self.corpus_passages) else None

            # N-Gram Exact Match Verification
            sent_ngrams = self.get_ngrams(sentence, n=3)
            doc_ngrams = self.get_ngrams(matched_doc["text"], n=3) if matched_doc else set()
            
            jaccard_overlap = 0.0
            if sent_ngrams and doc_ngrams:
                intersection = len(sent_ngrams.intersection(doc_ngrams))
                union = len(sent_ngrams.union(doc_ngrams))
                jaccard_overlap = intersection / union if union > 0 else 0.0

            # Final match weight combines vector similarity and exact n-gram overlap
            hybrid_score = (similarity * 0.7) + (jaccard_overlap * 0.3)

            if hybrid_score >= threshold or similarity > 0.82:
                plagiarized_count += 1
                matches.append({
                    "sentence": sentence,
                    "similarity_score": round(similarity * 100, 1),
                    "exact_ngram_overlap": round(jaccard_overlap * 100, 1),
                    "matched_source": matched_doc["source"] if matched_doc else "Unknown Source",
                    "matched_snippet": matched_doc["text"][:150] + "..." if matched_doc else ""
                })

        overall_score = (plagiarized_count / len(sentences)) * 100 if sentences else 0.0

        return {
            "overall_plagiarism_score": round(overall_score, 1),
            "matched_sentences_count": plagiarized_count,
            "matches": matches
        }
