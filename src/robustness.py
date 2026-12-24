"""Penanda pada SMS asli serta gangguan terkontrol. Tidak ada input model atau label."""
import random
import re
import pandas as pd

from .feature_engineering import normalisasi_leetspeak_terjaga as normalize

PROTECTED = re.compile(r"https?://\S+|www\.\S+|\b[\w.+-]+@[\w.-]+\.\w+\b", re.I)
TOKENS = re.compile(PROTECTED.pattern + r"|\w+|[^\w]", re.I)
# Minimal tiga huruf tunggal, misalnya F.R.E.E atau F R E E.
SEPARATED = re.compile(r"(?<!\w)[a-z](?:[.*_-][a-z]){2,}(?!\w)", re.I)
SPACED = re.compile(r"(?<!\w)[a-z](?:\s+[a-z]){2,}(?!\w)", re.I)
DIGITS = dict(zip("oieast", "013457"))


def indicators(texts):
    """Indikasi bentuk tulisan, bukan klaim niat mengelabui model."""
    body = texts.str.replace(PROTECTED, " ", regex=True)
    flags = pd.DataFrame({
        "digit_token": body.map(normalize).ne(body),
        "symbol_run": body.str.contains(SEPARATED),
        "space_run": body.str.contains(SPACED),
    })
    flags["flag"] = flags.any(axis=1)
    return flags


def variants(text, row_id, seed, probability):
    """Buat semua kondisi dari sumber yang sama. Set kata sasaran identik per ID dan seed."""
    rng = random.Random(seed * 1_000_000 + int(row_id))
    tokens = TOKENS.findall(text)
    assert "".join(tokens) == text
    eligible = {}
    for i, word in enumerate(tokens):
        if not (word.isascii() and word.isalpha() and len(word) >= 4):
            continue
        digits = [j for j, ch in enumerate(word.lower()) if ch in DIGITS]
        swaps = [j for j in range(1, len(word)-2) if word[j].lower() != word[j+1].lower()]
        if digits and swaps:
            eligible[i] = digits, swaps

    selected = [i for i in eligible if rng.random() < probability]
    if eligible and not selected:
        selected = [rng.choice(list(eligible))]
    out = {k: tokens.copy() for k in ("digit", "swap", "dot", "mixed")}
    for i in selected:
        word = tokens[i]
        d = rng.choice(eligible[i][0])
        j = rng.choice(eligible[i][1])
        cut = rng.randrange(1, len(word))
        out["digit"][i] = word[:d] + DIGITS[word[d].lower()] + word[d+1:]
        out["swap"][i] = word[:j] + word[j+1] + word[j] + word[j+2:]
        out["dot"][i] = word[:cut] + "." + word[cut:]
        out["mixed"][i] = out[rng.choice(("digit", "swap", "dot"))][i]
    return {**{k: "".join(v) for k, v in out.items()}, "words_changed": len(selected)}


def paired_inputs(test, seed, stress):
    rows = [variants(r.teks, r.id_baris, seed, stress["word_probability"])
            for r in test.itertuples()]
    inputs = pd.DataFrame(rows, index=test.index)
    for condition in stress["conditions"]:
        assert inputs[condition].ne(test.teks).equals(inputs.words_changed.gt(0))
    return inputs
