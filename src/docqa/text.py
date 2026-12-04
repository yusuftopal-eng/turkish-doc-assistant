"""Turkish-aware text normalisation, tokenisation and sentence splitting.

Turkish is agglutinative: "sözleşmenin", "sözleşmeler", "sözleşmede" are all the same word for search purposes.
We use fixed-prefix stemming (keep the first 5 characters), which Can et al. (2008, "Information retrieval on
Turkish texts", JASIST) found to perform on par with lemmatisers for Turkish retrieval while needing no dictionary.
"""

from __future__ import annotations

import re
import unicodedata

PREFIX_LEN = 5

# Users often type without Turkish characters ("odeme" for "ödeme"), so both sides are folded to ASCII.
_FOLD = str.maketrans({"ı": "i", "ğ": "g", "ü": "u", "ş": "s", "ö": "o", "ç": "c", "â": "a", "î": "i", "û": "u"})

STOPWORDS = frozenset(
    [
        "acaba",
        "ama",
        "ancak",
        "artik",
        "aslinda",
        "az",
        "bana",
        "bazi",
        "belki",
        "ben",
        "benden",
        "beni",
        "benim",
        "bile",
        "bir",
        "biri",
        "birkac",
        "birsey",
        "biz",
        "bize",
        "bizi",
        "bizim",
        "bu",
        "buna",
        "bunda",
        "bundan",
        "bunu",
        "bunun",
        "burada",
        "cok",
        "cunku",
        "da",
        "daha",
        "de",
        "defa",
        "diye",
        "en",
        "gibi",
        "hem",
        "hep",
        "hepsi",
        "her",
        "hic",
        "icin",
        "ile",
        "ise",
        "kez",
        "ki",
        "kim",
        "mi",
        "mu",
        "nasil",
        "ne",
        "neden",
        "nerde",
        "nerede",
        "nereye",
        "nicin",
        "niye",
        "o",
        "olan",
        "olarak",
        "oldu",
        "olur",
        "olsa",
        "ona",
        "ondan",
        "onlar",
        "onu",
        "onun",
        "oyle",
        "sanki",
        "siz",
        "size",
        "sizi",
        "sizin",
        "sey",
        "su",
        "tum",
        "ve",
        "veya",
        "ya",
        "yani",
        "yine",
        "zaten",
        "var",
        "yok",
        "midir",
        "nedir",
        "hangi",
        "kac",
        "kadar",
        "sonra",
        "once",
        "uzere",
        "dolayi",
        "gore",
        "icinde",
        "neler",
        "nelerdir",
        "kimdir",
        "miyim",
        "misin",
        "musun",
        "muyum",
        "miyiz",
        "edebilir",
        "edebilirim",
        "yapabilir",
        "yapabilirim",
        "gerek",
        "gerekir",
        "gerekiyor",
        "gerekli",
        "lazim",
        "olmali",
        "olmalidir",
        "yapmaliyim",
        "yapmali",
        "yapmam",
        "mumkun",
    ]
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
# Abbreviations that end with a dot but do not end a sentence.
_ABBREV = ("vb.", "vs.", "örn.", "bkz.", "md.", "no.", "sn.", "dr.", "prof.", "doç.", "av.", "tel.", "s.", "st.")
_SENT_RE = re.compile(r"(?<=[.!?…])\s+(?=[\"'“(]?[A-ZÇĞİÖŞÜ0-9])")


def turkish_lower(text: str) -> str:
    """Lower-cases with Turkish dotted/dotless I rules (str.lower maps 'I' to 'i', which is wrong for Turkish)."""
    return text.replace("I", "ı").replace("İ", "i").lower()


def fold(text: str) -> str:
    """Lower-case, map Turkish letters to ASCII and drop any remaining diacritics."""
    text = turkish_lower(text).translate(_FOLD)
    text = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def stem(token: str) -> str:
    return token[:PREFIX_LEN]


def tokenize(text: str, *, keep_stopwords: bool = False) -> list[str]:
    """Search tokens: folded, stop words removed, prefix-stemmed. Numbers are kept whole (amounts, article numbers)."""
    out: list[str] = []
    for tok in _TOKEN_RE.findall(fold(text)):
        if not keep_stopwords and tok in STOPWORDS:
            continue
        if tok.isdigit():
            out.append(tok)
        elif len(tok) > 1:
            out.append(stem(tok))
    return out


def split_sentences(text: str) -> list[str]:
    """Splits on sentence punctuation followed by an upper-case start, without breaking common abbreviations."""
    text = re.sub(r"[ \t]+", " ", text).strip()
    if not text:
        return []
    parts = _SENT_RE.split(text)
    sentences: list[str] = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if sentences and turkish_lower(sentences[-1]).endswith(_ABBREV):
            sentences[-1] = f"{sentences[-1]} {part}"
        else:
            sentences.append(part)
    return sentences
