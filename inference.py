import requests
import yaml
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
import logging
import re
from typing import List, Dict, Union
from sentence_transformers import SentenceTransformer, util
from concurrent.futures import ThreadPoolExecutor, as_completed

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

config_path = Path(__file__).parent.parent.parent / "config" / "config.yaml"

GENRE_KEYWORDS = {
    "horror": [
        "dark", "scary", "frightening", "terrifying", "haunted", "ghost", "demon", "evil", "blood", "death",
        "scream", "nightmare", "monster", "creepy", "sinister", "macabre", "spine-chilling", "eerie",
        "shadows", "midnight", "graveyard", "cemetery", "witch", "vampire", "zombie", "supernatural",
        "thunder", "creaking", "whispers", "cold wind", "fog", "mist", "footsteps"
    ],
    "mystery": [
        "detective", "clue", "investigate", "murder", "crime", "suspect", "evidence", "puzzle",
        "secret", "hidden", "solve", "case", "witness", "alibi", "interrogate", "conspiracy", "enigma",
        "riddle", "disappearance", "missing", "search", "discovery", "revelation", "truth",
        "footprint", "note", "door creak", "locked", "shadow"
    ],
    "romance": [
        "love", "heart", "kiss", "romantic", "passion", "beloved", "darling", "embrace", "tender",
        "affection", "wedding", "proposal", "valentine", "couple", "relationship", "intimate", "soulmate",
        "forever", "together", "marriage", "honeymoon", "date", "flowers", "sunset", "moonlight"
    ],
    # Add other genres as needed
}

EMOTION_TO_GENRE_MAP = {
    "fear": ["horror", "thriller"],
    "surprise": ["mystery", "thriller"],
    "sadness": ["drama"],
    "anger": ["action", "thriller"],
    "joy": ["comedy", "romance"],
    "love": ["romance"],
    "excitement": ["adventure", "action"],
    "curiosity": ["mystery", "sci-fi"],
    "nervousness": ["horror", "thriller"],
    "neutral": ["drama"]
}

class GenrePredictor:
    def __init__(self, model_name: str = "joeddav/distilbert-base-uncased-go-emotions-student",
                 embed_model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.classifier = None
        self.config_loaded = False

        # Load transformer model
        try:
            logger.info(f"Loading transformer model: {model_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
            self.model.eval()
            device = 0 if torch.cuda.is_available() else -1
            self.classifier = pipeline(
                "text-classification",
                model=self.model,
                tokenizer=self.tokenizer,
                return_all_scores=True,
                device=device
            )
            logger.info(f"✅ Transformer model loaded on {'GPU' if device==0 else 'CPU'}")
        except Exception as e:
            logger.warning(f"Transformer model load failed: {e}")

        # Load sentence embedding model
        try:
            logger.info(f"Loading embedding model: {embed_model_name}")
            self.embed_model = SentenceTransformer(embed_model_name)
            # Precompute keyword embeddings
            self.keyword_embeddings = {}
            for g, kws in GENRE_KEYWORDS.items():
                for kw in kws:
                    emb = self.embed_model.encode(kw, convert_to_tensor=True)
                    self.keyword_embeddings[kw] = (emb, g)
            logger.info("✅ Embedding model loaded for semantic matching")
        except Exception as e:
            logger.warning(f"Embedding model load failed: {e}")
            self.embed_model = None
            self.keyword_embeddings = {}

        # Load uClassify config
        try:
            if config_path.exists():
                with open(config_path, "r") as f:
                    config = yaml.safe_load(f)
                self.uclassify_endpoint = config.get('api', {}).get('uclassify', {}).get('endpoint')
                self.uclassify_key = config.get('api', {}).get('uclassify', {}).get('read_key')
                self.config_loaded = True
            else:
                self.uclassify_endpoint = None
                self.uclassify_key = None
        except Exception:
            self.uclassify_endpoint = None
            self.uclassify_key = None

    def preprocess_text(self, text: str) -> str:
        return re.sub(r'[^\w\s]', ' ', text.lower()).strip()

    def split_into_sentences(self, text: str) -> List[str]:
        sentences = re.split(r'(?<=[.!?])\s+|\n+', text.strip())
        return [s for s in sentences if s]

    def predict_by_keywords(self, text: str, min_matches: int = 1) -> List[str]:
        text_clean = self.preprocess_text(text)
        words_set = set(text_clean.split())
        genre_scores = {}
        for genre, keywords in GENRE_KEYWORDS.items():
            matches = sum(1 + 0.5*(kw in words_set) for kw in keywords if kw in text_clean)
            if matches >= min_matches:
                score = matches / len(words_set) if words_set else matches
                genre_scores[genre] = score
        sorted_genres = sorted(genre_scores.items(), key=lambda x: x[1], reverse=True)
        return [g for g, s in sorted_genres if s >= 0.1] if sorted_genres else []

    def predict_by_semantics(self, sentence: str, threshold: float = 0.5) -> List[str]:
        """
        Semantic/fuzzy matching using sentence embeddings
        """
        if not self.embed_model:
            return []
        sent_emb = self.embed_model.encode(sentence, convert_to_tensor=True)
        genres_found = set()
        for kw, (kw_emb, genre) in self.keyword_embeddings.items():
            sim = util.pytorch_cos_sim(sent_emb, kw_emb)
            if sim >= threshold:
                genres_found.add(genre)
        return list(genres_found)

    def extract_sound_keywords(self, text: str, genres: List[str]) -> List[str]:
        text_clean = self.preprocess_text(text)
        sfx_keywords = []
        for g in genres:
            for kw in GENRE_KEYWORDS.get(g, []):
                if kw in text_clean and kw not in sfx_keywords:
                    sfx_keywords.append(kw)
        return sfx_keywords

    def process_sentence(self, sentence: str) -> Dict[str, Union[str, list]]:
        """
        Predict genre + sound keywords for a single sentence
        """
        genres = self.predict_by_keywords(sentence)
        sem_genres = self.predict_by_semantics(sentence)
        for g in sem_genres:
            if g not in genres:
                genres.append(g)
        sfx = self.extract_sound_keywords(sentence, genres)
        return {
            "sentence": sentence,
            "detected_genres": genres,
            "sound_keywords": sfx
        }

    def predict_scene(self, text: str, max_workers: int = 8) -> List[Dict[str, Union[str, list]]]:
        """
        Parallelized sentence-level prediction for large documents
        """
        sentences = self.split_into_sentences(text)
        results = []

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_sentence = {executor.submit(self.process_sentence, s): s for s in sentences}
            for future in as_completed(future_to_sentence):
                results.append(future.result())

        # Keep original sentence order
        results.sort(key=lambda x: sentences.index(x['sentence']))
        return results
