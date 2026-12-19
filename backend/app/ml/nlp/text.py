"""
Text cleaning and simple text facts, all deterministic.

- clean(): HTML out, URLs / emails / phone numbers / people's names replaced by a tag, spaces
  normalised. The same function runs inside the model pipeline (TextCleaner), so text sent to
  /predict is cleaned exactly like the training text.
- language(): a cheap guess from the script and English stopwords (no extra library); Hinglish
  in Latin script shows up as "few English stopwords".
- entities(): spaCy NER counts and the most mentioned organisations / places (never people).
"""

import html
import re
from collections import Counter
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from app.ml.nlp import pretrained


# HTML tags, but never our own mask tags: text cleaned once may be cleaned again (a prepared version)
TAG_RE = re.compile(r"<(?!(?:url|email|phone|person)>)[^>]{1,200}>")
URL_RE = re.compile(r"\b(?:https?://|www\.)\S+", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
PHONE_RE = re.compile(r"(?<![\w])(?:\+?\d[\d\s().-]{7,}\d)(?![\w])")
DATE_RE = re.compile(r"^\d{4}[-/.]\d{1,2}[-/.]\d{1,2}$|^\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}$")
PHONE_DIGITS = (9, 15)
SPACE_RE = re.compile(r"\s+")
WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
MASKS = ("<url>", "<email>", "<phone>", "<person>")

ENGLISH_STOPWORDS = frozenset(
    "the a an and or but if of to in on at by for with from as is are was were be been being it this that these "
    "those i you he she we they me my your our their his her its not no do does did have has had will would can "
    "could should very so just also than then there here what which who when where why how all any some more most "
    "about into over after before again only own same too up down out off".split())
ENGLISH_MIN_SHARE = 0.15     # below this share of stopwords the text is probably not English
NON_LATIN_MIN_SHARE = 0.2    # above this share of non-Latin letters the text is not English
LANGUAGE_SAMPLE = 2_000
NER_SAMPLE = 5_000
NER_MAX_CHARS = 1_000
INSIGHT_LABELS = ("ORG", "GPE", "LOC", "PRODUCT", "EVENT")  # never PERSON: names are personal data
TOP_ENTITIES = 10


@dataclass(frozen=True)
class TextPrep:
    strip_html: bool = True
    mask_urls: bool = True
    mask_emails: bool = True
    mask_phones: bool = True
    mask_names: bool = False   # needs the spaCy model
    drop_duplicates: bool = True
    min_chars: int = 3
    ner_model: str | None = None

    def as_dict(self) -> dict:
        return asdict(self)


def _phone(match: re.Match) -> str:
    """Only digit runs that look like a phone number: 9-15 digits and not a date."""
    value = match.group(0)
    digits = sum(ch.isdigit() for ch in value)
    if DATE_RE.match(value.strip()) or not PHONE_DIGITS[0] <= digits <= PHONE_DIGITS[1]:
        return value
    return "<phone>"


def _clean_one(value: str, prep: TextPrep) -> str:
    text = value
    if prep.strip_html:
        text = html.unescape(TAG_RE.sub(" ", text))
    if prep.mask_urls:
        text = URL_RE.sub("<url>", text)
    if prep.mask_emails:
        text = EMAIL_RE.sub("<email>", text)
    if prep.mask_phones:
        text = PHONE_RE.sub(_phone, text)
    return SPACE_RE.sub(" ", text).strip()


def _mask_names(texts: list[str], model_key: str) -> list[str]:
    nlp = pretrained.load_spacy(model_key)
    out = []
    for text, doc in zip(texts, nlp.pipe((t[:NER_MAX_CHARS * 20] for t in texts), batch_size=64)):
        spans = [e for e in doc.ents if e.label_ in ("PERSON", "PER")]
        for ent in reversed(spans):  # right to left keeps the earlier offsets valid
            text = text[:ent.start_char] + "<person>" + text[ent.end_char:]
        out.append(text)
    return out


def clean(series: pd.Series, prep: TextPrep) -> pd.Series:
    """Row-wise cleaning; missing values stay missing."""
    mask = series.notna()
    values = [_clean_one(str(v), prep) for v in series[mask]]
    if prep.mask_names and prep.ner_model and values:
        values = _mask_names(values, prep.ner_model)
    out = series.astype(object).copy()
    out[mask] = values
    return out


def join_columns(frame: pd.DataFrame, columns: list[str]) -> pd.Series:
    """Several text columns read as one text ("subject | body")."""
    if len(columns) == 1:
        return frame[columns[0]].fillna("").astype(str)
    return frame[columns].fillna("").astype(str).agg(" | ".join, axis=1)


class TextCleaner(BaseEstimator, TransformerMixin):
    """The cleaning step inside a model pipeline: the same rules at training and at /predict."""

    def __init__(self, columns: list[str], prep: dict | None = None):
        self.columns = columns
        self.prep = prep

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        prep = TextPrep(**(self.prep or {}))
        X = X.copy()
        for column in self.columns:
            X[column] = clean(X[column], prep)
        return X


def language(texts: pd.Series) -> dict:
    """{"language": "en" | "other", "non_latin_share", "english_stopword_share"} from a sample."""
    sample = texts.dropna().astype(str)
    if len(sample) > LANGUAGE_SAMPLE:
        sample = sample.sample(LANGUAGE_SAMPLE, random_state=0)
    letters = latin = words = stop = 0
    for text in sample:
        for word in WORD_RE.findall(text.lower()):
            words += 1
            stop += word in ENGLISH_STOPWORDS
            letters += len(word)
            latin += sum(ch.isascii() for ch in word)
    non_latin = 1 - latin / letters if letters else 0.0
    stop_share = stop / words if words else 0.0
    english = non_latin < NON_LATIN_MIN_SHARE and stop_share >= ENGLISH_MIN_SHARE
    return {"language": "en" if english else "other", "non_latin_share": round(non_latin, 4),
            "english_stopword_share": round(stop_share, 4), "sampled_texts": int(len(sample))}


def stats(texts: pd.Series) -> dict:
    """Length, emptiness and duplicates of one text column."""
    as_text = texts.dropna().astype(str).str.strip()
    lengths = as_text.str.len()
    words = as_text.str.split().str.len()
    non_empty = as_text[as_text != ""]
    return {"rows": int(len(texts)), "missing": int(texts.isna().sum() + (as_text == "").sum()),
            "avg_chars": round(float(lengths.mean()), 1) if len(lengths) else 0.0,
            "median_words": float(np.median(words)) if len(words) else 0.0,
            "max_chars": int(lengths.max()) if len(lengths) else 0,
            "duplicates": int(non_empty.duplicated().sum()),
            "duplicate_share": round(float(non_empty.duplicated().mean()), 4) if len(non_empty) else 0.0}


def entities(texts: pd.Series, model_key: str) -> dict:
    """Entity counts by type, and the most mentioned organisations / places (never people)."""
    nlp = pretrained.load_spacy(model_key)
    sample = texts.dropna().astype(str)
    if len(sample) > NER_SAMPLE:
        sample = sample.sample(NER_SAMPLE, random_state=0)
    by_type: Counter = Counter()
    top: dict[str, Counter] = {label: Counter() for label in INSIGHT_LABELS}
    for doc in nlp.pipe((t[:NER_MAX_CHARS] for t in sample), batch_size=64):
        for ent in doc.ents:
            by_type[ent.label_] += 1
            if ent.label_ in top:
                top[ent.label_][ent.text.strip()] += 1
    return {"sampled_texts": int(len(sample)), "counts": dict(by_type.most_common()),
            "top": {label: [{"text": t, "count": c} for t, c in counter.most_common(TOP_ENTITIES)]
                    for label, counter in top.items() if counter}}
