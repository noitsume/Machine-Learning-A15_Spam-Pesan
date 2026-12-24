"""Feature engineering: context-aware leetspeak normalization, lexical regex features, TF-IDF."""

from __future__ import annotations

import re
from typing import Dict, List

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MaxAbsScaler

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w.-]+\.\w+\b")
CURRENCY_PCT_RE = re.compile(r"[$£€%]")
TOKEN_ALNUM_RE = re.compile(r"[A-Za-z0-9]+")

# Preserve URLs, emails, pure digits, ordinals, and common unit/network tokens
ORDINAL_RE = re.compile(r"^\d+(st|nd|rd|th)$", re.IGNORECASE)
UNIT_RE = re.compile(
    r"^\d+(g|gb|mb|kb|tb|h|hr|hrs|min|mins|sec|secs|s|m|cm|mm|km|kg|mg|ml|am|pm|p|k|x|d|w|wk|wks|yr|yrs|yrly|px)$",
    re.IGNORECASE,
)
# Token matcher keeping punctuation, URLs, emails intact while inspecting alphanumeric words
SPLIT_RE = re.compile(r"(https?://\S+|www\.\S+|\b[\w.+-]+@[\w.-]+\.\w+\b|[A-Za-z0-9]+)")

LEET_DECODE_MAP: Dict[str, str] = {
    "0": "o",
    "1": "i",
    "3": "e",
    "4": "a",
    "5": "s",
    "7": "t",
}
LEET_DIGIT_SET = set(LEET_DECODE_MAP.keys())

LEXICAL_FEATURE_NAMES: List[str] = [
    "len_char",
    "len_word",
    "upper_ratio",
    "digit_count",
    "digit_ratio",
    "alnum_mixed_count",
    "has_url",
    "has_currency_or_pct",
    "excl_count",
    "quest_count",
]


def _normalize_token(tok: str) -> str:
    """Normalize a single alphanumeric token only if it looks like leetspeak obfuscation."""
    if tok.isalpha() or tok.isdigit():
        return tok
    if ORDINAL_RE.match(tok) or UNIT_RE.match(tok):
        return tok

    n_alpha = sum(c.isalpha() for c in tok)
    n_digit = sum(c.isdigit() for c in tok)
    if n_alpha < 2 or n_digit < 1:
        return tok

    # Avoid corrupting alphanumeric codes / short IDs like "B4U" only? Keep >=40% letters
    if (n_alpha / len(tok)) < 0.40:
        return tok

    # Only decode if every digit inside the token belongs to the leetspeak mapping
    if not all(c in LEET_DIGIT_SET for c in tok if c.isdigit()):
        return tok

    decoded_chars = []
    for i, ch in enumerate(tok):
        if ch in LEET_DECODE_MAP:
            # Preserve casing loosely: uppercase if previous/next letter is uppercase or token is all-caps
            rep = LEET_DECODE_MAP[ch]
            if tok[0].isupper() and i == 0:
                rep = rep.upper()
            elif all(c.isupper() for c in tok if c.isalpha()):
                rep = rep.upper()
            decoded_chars.append(rep)
        else:
            decoded_chars.append(ch)
    return "".join(decoded_chars)


def normalisasi_leetspeak_terjaga(teks: str) -> str:
    """Context-aware leetspeak normalization that preserves meaningful numbers/URLs/emails.

    Examples:
        "D1scount 40% in every pr0duct just for t0day!"
            -> "Discount 40% in every product just for today!"
        "M1ra, please br1ng the blue n0tebook to our meeting at 6:15."
            -> "Mira, please bring the blue notebook to our meeting at 6:15."
        "Call 0800123456 now to win £500 free!"
            -> "Call 0800123456 now to win £500 free!"
    """

    def _repl(match: re.Match) -> str:
        seg = match.group(0)
        if URL_RE.fullmatch(seg) or EMAIL_RE.fullmatch(seg):
            return seg
        return _normalize_token(seg)

    return SPLIT_RE.sub(_repl, str(teks))


class LeetspeakNormalizer(BaseEstimator, TransformerMixin):
    """Stateless sklearn transformer wrapping normalisasi_leetspeak_terjaga."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return [normalisasi_leetspeak_terjaga(t) for t in X]


class LexicalFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extract 10 non-negative lexical/style features from SMS texts (pre-normalization)."""

    def __init__(self, sparse_output: bool = True):
        self.sparse_output = sparse_output

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = []
        for text in X:
            s = str(text)
            n_char = len(s)
            words = s.split()
            n_word = len(words)
            n_alpha = sum(ch.isalpha() for ch in s)
            n_upper = sum(ch.isupper() for ch in s)
            n_digit = sum(ch.isdigit() for ch in s)
            upper_ratio = (n_upper / n_alpha) if n_alpha > 0 else 0.0
            digit_ratio = (n_digit / n_char) if n_char > 0 else 0.0

            alnum_mixed = 0
            for tok in TOKEN_ALNUM_RE.findall(s):
                if any(c.isalpha() for c in tok) and any(c.isdigit() for c in tok):
                    alnum_mixed += 1

            has_url = 1.0 if URL_RE.search(s) else 0.0
            has_curr_pct = 1.0 if CURRENCY_PCT_RE.search(s) else 0.0
            excl_count = float(s.count("!"))
            quest_count = float(s.count("?"))

            rows.append(
                [
                    float(n_char),
                    float(n_word),
                    float(upper_ratio),
                    float(n_digit),
                    float(digit_ratio),
                    float(alnum_mixed),
                    has_url,
                    has_curr_pct,
                    excl_count,
                    quest_count,
                ]
            )
        arr = np.asarray(rows, dtype=np.float32)
        if self.sparse_output:
            return sparse.csr_matrix(arr, dtype=np.float32)
        return arr

    def get_feature_names_out(self, input_features=None):
        return np.array(LEXICAL_FEATURE_NAMES, dtype=object)


def build_feature_union(
    use_char: bool = True,
    use_lexical: bool = False,
    use_leetspeak_norm: bool = False,
    scale_lexical_for_nb: bool = False,
    word_max_features: int = 30000,
    char_max_features: int = 50000,
    min_df: int = 2,
    sublinear_tf: bool = True,
) -> FeatureUnion:
    """Build modular FeatureUnion with zero leakage (all vectorizers/scalers fit inside Pipeline)."""
    tfidf_transformers = [
        (
            "kata",
            TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=min_df,
                max_df=1.0,
                max_features=word_max_features,
                sublinear_tf=sublinear_tf,
                dtype=np.float32,
            ),
        )
    ]
    if use_char:
        tfidf_transformers.append(
            (
                "karakter",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(3, 5),
                    min_df=min_df,
                    max_df=1.0,
                    max_features=char_max_features,
                    sublinear_tf=sublinear_tf,
                    dtype=np.float32,
                ),
            )
        )

    tfidf_union = FeatureUnion(tfidf_transformers)

    if use_leetspeak_norm:
        text_branch = Pipeline([("leet_norm", LeetspeakNormalizer()), ("tfidf", tfidf_union)])
    else:
        text_branch = tfidf_union

    branches = [("teks", text_branch)]

    if use_lexical:
        if scale_lexical_for_nb:
            lex_branch = Pipeline(
                [("extract", LexicalFeatureExtractor(sparse_output=True)), ("scale", MaxAbsScaler())]
            )
        else:
            lex_branch = LexicalFeatureExtractor(sparse_output=True)
        branches.append(("leksikal", lex_branch))

    return FeatureUnion(branches)


def get_feature_names(feature_union: FeatureUnion) -> np.ndarray:
    """Extract ordered human-readable feature names matching transformed columns."""
    names: List[str] = []
    for branch_name, transformer in feature_union.transformer_list:
        if branch_name == "teks":
            if isinstance(transformer, Pipeline):
                inner_union = transformer.named_steps["tfidf"]
            else:
                inner_union = transformer
            for sub_name, vec in inner_union.transformer_list:
                for feat in vec.get_feature_names_out():
                    names.append(f"{sub_name}__{feat}")
        elif branch_name == "leksikal":
            for feat in LEXICAL_FEATURE_NAMES:
                names.append(f"leksikal__{feat}")
        else:
            for feat in transformer.get_feature_names_out():
                names.append(f"{branch_name}__{feat}")
    return np.array(names, dtype=object)


def get_feature_group_slices(feature_union: FeatureUnion) -> Dict[str, slice]:
    """Return column index slices for each feature group (kata, karakter, leksikal)."""
    slices: Dict[str, slice] = {}
    offset = 0
    for branch_name, transformer in feature_union.transformer_list:
        if branch_name == "teks":
            inner_union = transformer.named_steps["tfidf"] if isinstance(transformer, Pipeline) else transformer
            for sub_name, vec in inner_union.transformer_list:
                width = len(vec.vocabulary_)
                slices[sub_name] = slice(offset, offset + width)
                offset += width
        elif branch_name == "leksikal":
            width = len(LEXICAL_FEATURE_NAMES)
            slices["leksikal"] = slice(offset, offset + width)
            offset += width
    return slices
