"""Read-only profiling and inspection of text datasets.

Builds on ``TextDataset`` produced by ``load_text_dataset``. The profiler
never modifies the underlying DataFrame, labels, or source files. Every
number in the returned report is a plain Python type so the report can be
serialized with ``json.dumps``.

Language detection is a lightweight, dependency-free heuristic based on
Unicode script and common stopwords for Indonesian and English. It is meant
for dataset inspection only and is not a substitute for a trained language
identification model.
"""

import math
import re
import unicodedata
from collections import Counter

import pandas as pd

from src.nlp.text_loader import TextDataset


_WORD_PATTERN = re.compile(r"[^\W\d_]+", re.UNICODE)
_URL_PATTERN = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_HTML_PATTERN = re.compile(r"<\s*/?\s*[a-zA-Z][^>]*>")
_WHITESPACE_PATTERN = re.compile(r"\s+")

INDONESIAN_STOPWORDS = frozenset({
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "dengan", "untuk",
    "tidak", "ada", "akan", "pada", "juga", "saya", "kami", "kita",
    "mereka", "dia", "adalah", "karena", "atau", "sudah", "belum",
    "bisa", "dalam", "oleh", "sangat", "tapi", "tetapi", "jika", "kalau",
    "lebih", "sama", "hanya", "masih", "banyak", "seperti", "nya",
    "aku", "kamu", "gak", "nggak", "tak", "sekali", "bagus", "buruk",
})

ENGLISH_STOPWORDS = frozenset({
    "the", "and", "is", "are", "was", "were", "to", "of", "in", "on",
    "for", "with", "this", "that", "it", "not", "be", "have", "has",
    "had", "but", "or", "if", "so", "very", "my", "i", "you", "we",
    "they", "he", "she", "at", "by", "from", "an", "a", "as", "do",
    "does", "did", "no", "can", "will", "would", "good", "bad", "great",
})

_STOPWORDS = {
    "id": INDONESIAN_STOPWORDS,
    "en": ENGLISH_STOPWORDS,
}


def _to_float(value):
    if value is None:
        return None
    value = float(value)
    if math.isnan(value) or math.isinf(value):
        return None
    return value


def _length_summary(values):
    if len(values) == 0:
        return {
            "count": 0,
            "min": None,
            "max": None,
            "mean": None,
            "median": None,
            "std": None,
            "p05": None,
            "p95": None,
        }

    series = pd.Series(values, dtype="float64")
    return {
        "count": int(series.size),
        "min": int(series.min()),
        "max": int(series.max()),
        "mean": _to_float(series.mean()),
        "median": _to_float(series.median()),
        "std": _to_float(series.std(ddof=0)),
        "p05": _to_float(series.quantile(0.05)),
        "p95": _to_float(series.quantile(0.95)),
    }


def normalize_text(text):
    """Normalize text for duplicate comparison only (never stored back)."""
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return _WHITESPACE_PATTERN.sub(" ", normalized).strip()


def tokenize_words(text):
    return _WORD_PATTERN.findall(text.casefold())


def _script_of(char):
    if not char.isalpha():
        return None
    if char.isascii():
        return "latin"
    try:
        name = unicodedata.name(char)
    except ValueError:
        return "other"
    if name.startswith("LATIN"):
        return "latin"
    return name.split(" ")[0].lower()


def detect_language(text, min_stopword_hits=1, min_margin=1):
    """Heuristic language guess for one text.

    Returns one of: ``"id"``, ``"en"``, ``"mixed"``, ``"unknown"``,
    ``"non_latin:<script>"``, or ``"empty"``.
    """
    if not isinstance(text, str) or not text.strip():
        return "empty"

    scripts = Counter(
        script for script in map(_script_of, text) if script is not None
    )
    if not scripts:
        return "unknown"

    dominant_script, dominant_count = scripts.most_common(1)[0]
    if dominant_script != "latin" and dominant_count / sum(
        scripts.values()
    ) >= 0.5:
        return f"non_latin:{dominant_script}"

    tokens = tokenize_words(text)
    hits = {
        language: sum(token in words for token in tokens)
        for language, words in _STOPWORDS.items()
    }

    best_language = max(hits, key=hits.get)
    best_hits = hits[best_language]
    other_hits = max(
        count for language, count in hits.items()
        if language != best_language
    )

    if best_hits < min_stopword_hits:
        return "unknown"
    if best_hits - other_hits < min_margin:
        return "mixed"
    return best_language


class TextProfiler:
    """Read-only profiler for a ``TextDataset``."""

    def __init__(
        self,
        dataset,
        text_columns=None,
        top_k=10,
        short_text_words=3,
        imbalance_threshold=3.0,
        max_label_classes=50,
        language_sample_size=5000,
        preview_chars=80,
        random_state=42,
    ):
        if not isinstance(dataset, TextDataset):
            raise TypeError("dataset must be a TextDataset.")

        dataframe = dataset.dataframe
        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("dataset.dataframe must be a pandas DataFrame.")

        if text_columns is None:
            text_columns = list(dataset.text_columns)
        elif isinstance(text_columns, str):
            text_columns = [text_columns]
        elif isinstance(text_columns, (list, tuple)):
            text_columns = list(text_columns)
        else:
            raise TypeError(
                "text_columns must be a string, list, tuple, or None."
            )

        if not text_columns:
            raise ValueError(
                "No text columns to profile. Pass text_columns explicitly "
                "or load the dataset with text_columns."
            )

        if len(text_columns) != len(set(text_columns)):
            raise ValueError("text_columns contains duplicates.")

        missing_columns = set(text_columns) - set(dataframe.columns)
        if missing_columns:
            raise ValueError(
                f"Text columns do not exist: {sorted(missing_columns)}"
            )

        if (
            dataset.target_column is not None
            and dataset.target_column in text_columns
        ):
            raise ValueError(
                "Target column cannot also be profiled as a text column."
            )

        for name, value in (
            ("top_k", top_k),
            ("short_text_words", short_text_words),
            ("max_label_classes", max_label_classes),
            ("language_sample_size", language_sample_size),
            ("preview_chars", preview_chars),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 1
            ):
                raise ValueError(f"{name} must be a positive integer.")

        if (
            isinstance(imbalance_threshold, bool)
            or not isinstance(imbalance_threshold, (int, float))
            or imbalance_threshold < 1
        ):
            raise ValueError("imbalance_threshold must be a number >= 1.")

        self.dataset = dataset
        self.dataframe = dataframe
        self.text_columns = text_columns
        self.target_column = dataset.target_column
        self.top_k = top_k
        self.short_text_words = short_text_words
        self.imbalance_threshold = float(imbalance_threshold)
        self.max_label_classes = max_label_classes
        self.language_sample_size = language_sample_size
        self.preview_chars = preview_chars
        self.random_state = random_state

    def _preview(self, text):
        text = _WHITESPACE_PATTERN.sub(" ", text).strip()
        if len(text) <= self.preview_chars:
            return text
        return text[: self.preview_chars - 3] + "..."

    def _profile_column(self, column):
        series = self.dataframe[column]
        total_rows = int(len(series))

        missing_mask = series.isna()
        missing_count = int(missing_mask.sum())

        present = series[~missing_mask]
        non_string_count = int(
            sum(not isinstance(value, str) for value in present)
        )
        texts = present[
            [isinstance(value, str) for value in present]
        ].astype(str)

        blank_mask = texts.str.strip() == ""
        empty_count = int(blank_mask.sum())
        non_empty = texts[~blank_mask]
        non_empty_count = int(len(non_empty))

        char_lengths = non_empty.str.len().tolist()
        word_counts = [len(text.split()) for text in non_empty]

        short_count = int(
            sum(count < self.short_text_words for count in word_counts)
        )

        normalized = non_empty.map(normalize_text)
        exact_counts = non_empty.value_counts()
        normalized_counts = normalized.value_counts()

        exact_duplicate_rows = int(
            (exact_counts[exact_counts > 1] - 1).sum()
        )
        normalized_duplicate_rows = int(
            (normalized_counts[normalized_counts > 1] - 1).sum()
        )
        duplicate_groups = normalized_counts[normalized_counts > 1]

        top_duplicates = []
        for key, count in duplicate_groups.head(self.top_k).items():
            first_index = normalized[normalized == key].index[0]
            top_duplicates.append({
                "text_preview": self._preview(non_empty.loc[first_index]),
                "count": int(count),
            })

        conflicting = self._conflicting_label_duplicates(
            normalized, duplicate_groups
        )

        url_rows = int(non_empty.str.contains(_URL_PATTERN).sum())
        html_rows = int(non_empty.str.contains(_HTML_PATTERN).sum())
        non_ascii_rows = int(
            sum(not text.isascii() for text in non_empty)
        )

        vocabulary = Counter()
        token_total = 0
        for text in non_empty:
            tokens = tokenize_words(text)
            token_total += len(tokens)
            vocabulary.update(tokens)

        language = self._language_profile(non_empty)

        def ratio(count):
            return _to_float(count / total_rows) if total_rows else None

        return {
            "column": column,
            "total_rows": total_rows,
            "missing_count": missing_count,
            "missing_ratio": ratio(missing_count),
            "empty_count": empty_count,
            "empty_ratio": ratio(empty_count),
            "non_string_count": non_string_count,
            "non_empty_count": non_empty_count,
            "char_length": _length_summary(char_lengths),
            "word_count": _length_summary(word_counts),
            "short_text_count": short_count,
            "short_text_word_threshold": self.short_text_words,
            "duplicates": {
                "exact_duplicate_rows": exact_duplicate_rows,
                "normalized_duplicate_rows": normalized_duplicate_rows,
                "normalized_duplicate_ratio": ratio(
                    normalized_duplicate_rows
                ),
                "duplicate_group_count": int(len(duplicate_groups)),
                "unique_normalized_texts": int(len(normalized_counts)),
                "top_duplicates": top_duplicates,
                "conflicting_label_groups": conflicting,
            },
            "noise": {
                "url_rows": url_rows,
                "html_tag_rows": html_rows,
                "non_ascii_rows": non_ascii_rows,
            },
            "vocabulary": {
                "token_count": int(token_total),
                "unique_tokens": int(len(vocabulary)),
                "top_tokens": [
                    {"token": token, "count": int(count)}
                    for token, count in vocabulary.most_common(self.top_k)
                ],
            },
            "language": language,
        }

    def _conflicting_label_duplicates(self, normalized, duplicate_groups):
        if self.target_column is None or duplicate_groups.empty:
            return {"group_count": 0, "row_count": 0, "examples": []}

        labels = self.dataframe.loc[normalized.index, self.target_column]
        frame = pd.DataFrame({"text": normalized, "label": labels})
        frame = frame[frame["text"].isin(duplicate_groups.index)]
        frame = frame.dropna(subset=["label"])

        label_sets = frame.groupby("text", sort=False)["label"].agg(
            lambda values: sorted({str(value) for value in values})
        )
        conflicts = label_sets[label_sets.map(len) > 1]

        examples = []
        for key, labels_for_text in conflicts.head(self.top_k).items():
            first_index = frame.index[frame["text"] == key][0]
            examples.append({
                "text_preview": self._preview(
                    str(self.dataframe.loc[first_index, normalized.name])
                ),
                "labels": labels_for_text,
            })

        row_count = int(frame["text"].isin(conflicts.index).sum())
        return {
            "group_count": int(len(conflicts)),
            "row_count": row_count,
            "examples": examples,
        }

    def _language_profile(self, non_empty):
        if len(non_empty) > self.language_sample_size:
            sample = non_empty.sample(
                n=self.language_sample_size,
                random_state=self.random_state,
            )
            sampled = True
        else:
            sample = non_empty
            sampled = False

        counts = Counter(detect_language(text) for text in sample)
        total = sum(counts.values())

        distribution = {
            language: {
                "count": int(count),
                "ratio": _to_float(count / total) if total else None,
            }
            for language, count in counts.most_common()
        }

        dominant = None
        if counts:
            dominant = counts.most_common(1)[0][0]

        return {
            "method": "stopword_and_script_heuristic",
            "sampled": sampled,
            "sample_size": int(total),
            "dominant": dominant,
            "distribution": distribution,
        }

    def _profile_target(self):
        if self.target_column is None:
            return None

        series = self.dataframe[self.target_column]
        total_rows = int(len(series))
        missing_count = int(series.isna().sum())
        present = series.dropna()
        unique_count = int(present.nunique())

        result = {
            "column": self.target_column,
            "total_rows": total_rows,
            "missing_count": missing_count,
            "missing_ratio": (
                _to_float(missing_count / total_rows) if total_rows else None
            ),
            "unique_count": unique_count,
            "is_classification_like": unique_count <= self.max_label_classes,
            "distribution": [],
            "majority_class": None,
            "minority_class": None,
            "imbalance_ratio": None,
            "is_imbalanced": False,
            "imbalance_threshold": self.imbalance_threshold,
        }

        if not result["is_classification_like"]:
            return result

        counts = present.value_counts()
        present_total = int(counts.sum())
        result["distribution"] = [
            {
                "label": str(label),
                "count": int(count),
                "ratio": (
                    _to_float(count / present_total)
                    if present_total else None
                ),
            }
            for label, count in counts.items()
        ]

        if len(counts) >= 1:
            result["majority_class"] = str(counts.index[0])
            result["minority_class"] = str(counts.index[-1])

        if len(counts) >= 2:
            ratio = counts.iloc[0] / counts.iloc[-1]
            result["imbalance_ratio"] = _to_float(ratio)
            result["is_imbalanced"] = bool(
                ratio >= self.imbalance_threshold
            )

        return result

    def _warnings(self, columns, target):
        warnings = []

        for item in columns:
            column = item["column"]
            total = item["total_rows"] or 1
            blank_ratio = (item["missing_count"] + item["empty_count"]) / total

            if blank_ratio > 0:
                warnings.append({
                    "code": "missing_or_empty_text",
                    "column": column,
                    "message": (
                        f"{item['missing_count']} missing and "
                        f"{item['empty_count']} empty values in '{column}'."
                    ),
                })
            if item["non_string_count"]:
                warnings.append({
                    "code": "non_string_values",
                    "column": column,
                    "message": (
                        f"{item['non_string_count']} non-string values "
                        f"in '{column}'."
                    ),
                })
            duplicates = item["duplicates"]
            if duplicates["normalized_duplicate_rows"]:
                warnings.append({
                    "code": "duplicate_texts",
                    "column": column,
                    "message": (
                        f"{duplicates['normalized_duplicate_rows']} "
                        f"duplicate rows in '{column}' after "
                        "normalization; check split leakage."
                    ),
                })
            conflicts = duplicates["conflicting_label_groups"]
            if conflicts["group_count"]:
                warnings.append({
                    "code": "conflicting_label_duplicates",
                    "column": column,
                    "message": (
                        f"{conflicts['group_count']} duplicate text groups "
                        f"in '{column}' have different labels; mark them "
                        "for review instead of changing labels."
                    ),
                })
            if item["short_text_count"]:
                warnings.append({
                    "code": "short_texts",
                    "column": column,
                    "message": (
                        f"{item['short_text_count']} texts in '{column}' "
                        f"have fewer than {self.short_text_words} words."
                    ),
                })
            if item["noise"]["html_tag_rows"]:
                warnings.append({
                    "code": "html_tags",
                    "column": column,
                    "message": (
                        f"{item['noise']['html_tag_rows']} texts in "
                        f"'{column}' contain HTML tags."
                    ),
                })
            languages = item["language"]["distribution"]
            detected = [
                language for language in languages
                if language not in {"empty", "unknown"}
            ]
            if len(detected) > 1:
                warnings.append({
                    "code": "multiple_languages",
                    "column": column,
                    "message": (
                        f"Heuristic found several languages in '{column}': "
                        f"{detected}."
                    ),
                })

        if target is not None:
            if target["missing_count"]:
                warnings.append({
                    "code": "missing_labels",
                    "column": target["column"],
                    "message": (
                        f"{target['missing_count']} rows have no label."
                    ),
                })
            if target["is_classification_like"]:
                if target["unique_count"] < 2:
                    warnings.append({
                        "code": "single_class_target",
                        "column": target["column"],
                        "message": "Target has fewer than two classes.",
                    })
                elif target["is_imbalanced"]:
                    warnings.append({
                        "code": "class_imbalance",
                        "column": target["column"],
                        "message": (
                            "Majority/minority ratio is "
                            f"{target['imbalance_ratio']:.2f}; consider "
                            "stratified splits and macro metrics."
                        ),
                    })
            else:
                warnings.append({
                    "code": "target_not_classification_like",
                    "column": target["column"],
                    "message": (
                        f"Target has {target['unique_count']} unique "
                        "values; label distribution was skipped."
                    ),
                })

        return warnings

    def profile(self):
        columns = [
            self._profile_column(column) for column in self.text_columns
        ]
        target = self._profile_target()

        return {
            "source_path": self.dataset.source_path,
            "row_count": int(len(self.dataframe)),
            "text_columns": list(self.text_columns),
            "target_column": self.target_column,
            "columns": columns,
            "target": target,
            "warnings": self._warnings(columns, target),
        }


def profile_text_dataset(dataset, **options):
    """Profile a ``TextDataset`` and return a JSON-serializable report."""
    return TextProfiler(dataset, **options).profile()
