"""Text preprocessing and normalization utilities with HTML entity and negation handling."""

from __future__ import annotations

import html
import re
import unicodedata
from dataclasses import dataclass
from typing import List, Set

NEGATION_WHITELIST: Set[str] = {
    "not", "no", "never", "none", "neither", "nor", "nothing", "nowhere",
    "hardly", "scarcely", "barely", "isn't", "isnt", "doesn't", "doesnt",
    "aren't", "arent", "won't", "wont", "cant", "can't", "cannot",
    "couldn't", "couldnt", "shouldn't", "shouldnt", "wouldn't", "wouldnt",
    "didn't", "didnt", "don't", "dont", "haven't", "havent", "hasn't",
    "hasnt", "hadn't", "hadnt", "wasn't", "wasnt", "weren't", "werent",
    "ain't", "aint", "bad", "poor",
}


@dataclass
class PreprocessingConfig:
    """Configuration for text cleaning and normalization."""

    normalize_unicode: bool = True
    unescape_html_entities: bool = True
    remove_html_tags: bool = True
    remove_urls: bool = True
    remove_emails: bool = True
    handle_emojis: bool = False
    preserve_sentiment_punctuation: bool = True
    lowercase: bool = False
    normalize_whitespace: bool = True
    min_chars: int = 10
    min_tokens: int = 2


class TextPreprocessor:
    """Configurable text cleaner preserving sentiment signals and negations."""

    def __init__(self, config: PreprocessingConfig | None = None) -> None:
        self.config = config or PreprocessingConfig()
        self.html_pattern = re.compile(r"<[^>]+>")
        self.url_pattern = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
        self.email_pattern = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
        self.emoji_pattern = re.compile(r"[\U00010000-\U0010ffff\u2600-\u27ff]", flags=re.UNICODE)
        self.whitespace_pattern = re.compile(r"\s+")
        self.non_sentiment_punct = re.compile(r"[^\w\s!?:;.,'\"-]")

    def clean_text(self, text: str) -> str:
        """Clean and normalize a single text string."""
        if not isinstance(text, str):
            raise TypeError(f"Expected str, got {type(text).__name__}")

        cleaned = text
        if self.config.unescape_html_entities:
            cleaned = html.unescape(cleaned)
        if self.config.normalize_unicode:
            cleaned = unicodedata.normalize("NFKD", cleaned)
        if self.config.remove_html_tags:
            cleaned = self.html_pattern.sub(" ", cleaned)
        if self.config.remove_urls:
            cleaned = self.url_pattern.sub(" ", cleaned)
        if self.config.remove_emails:
            cleaned = self.email_pattern.sub(" ", cleaned)
        if self.config.handle_emojis:
            cleaned = self.emoji_pattern.sub(" ", cleaned)
        if not self.config.preserve_sentiment_punctuation:
            cleaned = self.non_sentiment_punct.sub(" ", cleaned)
        if self.config.lowercase:
            cleaned = cleaned.lower()
        if self.config.normalize_whitespace:
            cleaned = self.whitespace_pattern.sub(" ", cleaned).strip()
        return cleaned

    def is_valid_length(self, text: str) -> bool:
        """Check minimum character and token length thresholds."""
        if len(text) < self.config.min_chars:
            return False
        if len(text.split()) < self.config.min_tokens:
            return False
        return True

    def transform_batch(self, texts: List[str]) -> List[str]:
        """Clean a batch of texts."""
        return [self.clean_text(t) for t in texts]
