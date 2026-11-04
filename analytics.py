import math
import re
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

class TextAnalyticsEngine:
    def __init__(self, model_name: str = "gpt2"):
        """Initializes GPT-2 model and tokenizer for statistical perplexity analysis."""
        self.tokenizer = GPT2Tokenizer.from_pretrained(model_name)
        self.model = GPT2LMHeadModel.from_pretrained(model_name)
        self.model.eval()

    def calculate_perplexity_and_burstiness(self, text: str):
        """Calculates model perplexity and sentence-level burstiness variance."""
        if not text.strip():
            return {"perplexity": 0.0, "burstiness": 0.0}

        encodings = self.tokenizer(text, return_tensors="pt")
        seq_len = encodings.input_ids.size(1)

        if seq_len == 0:
            return {"perplexity": 0.0, "burstiness": 0.0}

        max_length = self.model.config.n_positions
        stride = 512
        nlls = []

        for i in range(0, seq_len, stride):
            begin_loc = max(i + stride - max_length, 0)
            end_loc = min(i + stride, seq_len)
            trg_len = end_loc - i
            input_ids = encodings.input_ids[:, begin_loc:end_loc]
            target_ids = input_ids.clone()
            target_ids[:, :-trg_len] = -100

            with torch.no_grad():
                outputs = self.model(input_ids, labels=target_ids)
                neg_log_likelihood = outputs.loss * trg_len

            nlls.append(neg_log_likelihood)

        perplexity = math.exp(torch.stack(nlls).sum() / end_loc) if end_loc > 0 else 0.0

        # Burstiness score calculation across individual sentences
        sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if len(s.strip()) > 5]
        sentence_perplexities = []
        
        for sent in sentences:
            sent_enc = self.tokenizer(sent, return_tensors="pt")
            if sent_enc.input_ids.size(1) > 1:
                with torch.no_grad():
                    out = self.model(sent_enc.input_ids, labels=sent_enc.input_ids)
                    sentence_perplexities.append(math.exp(out.loss.item()))

        if len(sentence_perplexities) > 1:
            std_dev = float(torch.tensor(sentence_perplexities).std().item())
            mean_ppl = float(torch.tensor(sentence_perplexities).mean().item())
            burstiness = (std_dev - mean_ppl) / (std_dev + mean_ppl) if (std_dev + mean_ppl) > 0 else 0.0
        else:
            burstiness = 0.0

        return {
            "perplexity": round(perplexity, 2),
            "burstiness": round(burstiness, 3)
        }

    def calculate_readability(self, text: str):
        """Calculates Flesch Reading Ease score and Flesch-Kincaid Grade Level."""
        words = re.findall(r'\w+', text)
        sentences = [s for s in re.split(r'[.!?]+', text) if s.strip()]
        
        word_count = max(len(words), 1)
        sentence_count = max(len(sentences), 1)
        
        syllable_count = 0
        for word in words:
            word_lower = word.lower()
            count = len(re.findall(r'[aeiouy]+', word_lower))
            if word_lower.endswith('e') and not word_lower.endswith('le') and len(word_lower) > 2:
                count -= 1
            syllable_count += max(count, 1)

        ease = 206.835 - (1.015 * (word_count / sentence_count)) - (84.6 * (syllable_count / word_count))
        grade = (0.39 * (word_count / sentence_count)) + (11.8 * (syllable_count / word_count)) - 15.59

        return {
            "reading_ease": round(max(0, min(100, ease)), 1),
            "grade_level": round(max(0, grade), 1)
        }
