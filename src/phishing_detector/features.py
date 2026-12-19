"""Behavioural feature extraction shared by training and inference.

Ported from the original Colab notebook (cells "File tách các đặc trưng").
The same compiled regexes are used to (a) count the 5 behavioural signals and
(b) strip those signals out of the email body so they are never double-counted
between the text branch and the metadata branch.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

# --- compiled patterns (single source of truth for train + inference) -------
FILE_PAT = re.compile(
    r"\b[\w\-]+\.(?:pdf|docx|xlsx|zip|exe|png|jpg|txt|csv|dmg)\b", re.IGNORECASE
)
LINK_PAT = re.compile(
    r"(?:https?://\S+|www\.\S+|\b[\w\-]+(?:\.[a-z]{2,3})+\S*)", re.IGNORECASE
)
PHONE_PAT = re.compile(
    r"(?:\+?\d{1,3}[- .]?)?\(?[0-9]{3}\)?[- .]?[0-9]{3}[- .]?[0-9]{4}"
)
MONEY_PAT = re.compile(
    r"(?:\$|\b(?:usd|money|price|cash|dollar|dollars|euro|eur)\b)", re.IGNORECASE
)
HTML_PAT = re.compile(r"(?:<html|<div|<p|<a href|<img|src=)", re.IGNORECASE)

META_COLS = ["file_count", "link_count", "phone_count", "money_count", "html_count"]


def strip_signals(text: str) -> str:
    """Remove URLs/phones/money/files/HTML tags from the body, collapse spaces."""
    s = str(text)
    s = FILE_PAT.sub("", s)
    s = LINK_PAT.sub("", s)
    s = PHONE_PAT.sub("", s)
    s = MONEY_PAT.sub("", s)
    s = HTML_PAT.sub("", s)
    return re.sub(r"\s+", " ", s).strip()


def meta_counts(text: str) -> np.ndarray:
    """Return the 5 behavioural counts for a single email as float32 (1, 5)."""
    s = str(text)
    return np.array(
        [
            len(FILE_PAT.findall(s)),
            len(LINK_PAT.findall(s)),
            len(PHONE_PAT.findall(s)),
            len(MONEY_PAT.findall(s)),
            len(HTML_PAT.findall(s)),
        ],
        dtype=np.float32,
    ).reshape(1, 5)


def strip_and_count_features(texts) -> pd.DataFrame:
    """DataFrame with `stripped_text_body` + 5 count columns (training path)."""
    rows = []
    for text in texts:
        s = str(text)
        rows.append(
            {
                "stripped_text_body": strip_signals(s),
                "file_count": len(FILE_PAT.findall(s)),
                "link_count": len(LINK_PAT.findall(s)),
                "phone_count": len(PHONE_PAT.findall(s)),
                "money_count": len(MONEY_PAT.findall(s)),
                "html_count": len(HTML_PAT.findall(s)),
            }
        )
    return pd.DataFrame(rows)


def extract_features(texts) -> pd.DataFrame:
    """Original exploratory preview features (first-match strings, char ratios)."""
    features = []
    for text in texts:
        text_str = str(text)

        file_match = re.search(
            r"\b[\w\-]+\.(pdf|docx|xlsx|zip|exe|png|jpg|txt|csv|dmg)\b",
            text_str,
            re.IGNORECASE,
        )
        has_file = file_match.group(0) if file_match else "None"

        link_match = re.search(
            r"(https?://\S+|www\.\S+|\b[\w\-]+(\.[a-z]{2,3})+\S*)",
            text_str,
            re.IGNORECASE,
        )
        has_link = link_match.group(0) if link_match else "None"

        total_chars = len(text_str)

        upper_count = sum(1 for c in text_str if c.isupper())
        lower_count = sum(1 for c in text_str if c.islower())
        ratio_upper_lower = upper_count / lower_count if lower_count > 0 else 0.0

        excl_count = text_str.count("!")
        ratio_excl = excl_count / total_chars if total_chars > 0 else 0.0

        phone_match = re.search(
            r"(?:\+?\d{1,3}[- .]?)?\(?[0-9]{3}\)?[- .]?[0-9]{3}[- .]?[0-9]{4}",
            text_str,
        )
        phone_num = phone_match.group(0) if phone_match else "None"

        money_match = re.search(
            r"(?:\$|\b(?:usd|money|price|cash|dollar|dollars|euro|eur)\b)",
            text_str,
            re.IGNORECASE,
        )
        has_money = money_match.group(0) if money_match else "None"

        has_img_or_html = int(
            bool(re.search(r"(<html|<div|<p|<a href|<img|src=)", text_str, re.IGNORECASE))
        )

        features.append(
            {
                "file": has_file,
                "link": has_link,
                "total characters": total_chars,
                "ratio of uppercase to lowercase": round(ratio_upper_lower, 4),
                "ratio of exclamation marks": round(ratio_excl, 6),
                "phone numbers": phone_num,
                "money identifiers": has_money,
                "has image/has HTML": has_img_or_html,
            }
        )
    return pd.DataFrame(features)
