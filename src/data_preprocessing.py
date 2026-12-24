"""Data loading, SHA-256 verification, anti-leakage preprocessing, and evasion generator."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SEED: int = 42
EXPECTED_SHA256: str = "ba825b468b59fb229cc56c15a6c2d14d593a88051d54ea2f402166bf2ab894d3"

EXPECTED_SPLIT_COUNTS: Dict[str, int] = {
    "train": 46301,
    "validation": 9955,
    "test": 10032,
}

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
EMAIL_PATTERN = re.compile(r"\b[\w.+-]+@[\w.-]+\.\w+\b")

LEET_MAP_LIGHT: Dict[str, str] = {
    "o": "0",
    "O": "0",
    "i": "1",
    "I": "1",
    "e": "3",
    "E": "3",
    "a": "4",
    "A": "4",
    "s": "5",
    "S": "5",
}

LEET_MAP_MEDIUM: Dict[str, str] = {
    **LEET_MAP_LIGHT,
    "t": "7",
    "T": "7",
}

WORD_TOKEN_RE = re.compile(r"(\s+|https?://\S+|www\.\S+|\b[\w.+-]+@[\w.-]+\.\w+\b|[^A-Za-z0-9\s]+|[A-Za-z0-9]+)")


def get_project_root(start: Path | None = None) -> Path:
    """Resolve repository root whether called from root, scripts, or notebooks/."""
    cur = (start or Path.cwd()).resolve()
    for candidate in [cur, *cur.parents]:
        if (candidate / "data" / "raw" / "super_sms_dataset.csv").is_file() and (
            candidate / "src" / "data_preprocessing.py"
        ).is_file():
            return candidate
    raise FileNotFoundError(
        "Project root IF2116-ML-Project-A15 not found. "
        "Ensure data/raw/super_sms_dataset.csv and src/ are intact."
    )


def verify_sha256(path: Path, expected: str = EXPECTED_SHA256) -> str:
    """Compute SHA-256 of a file and assert it matches expected digest."""
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError(f"SHA-256 tidak cocok untuk {path.name}: {digest}")
    return digest


def load_raw_dataset(raw_csv_path: Path, verify: bool = True) -> Tuple[pd.DataFrame, str]:
    """Load Super SMS raw CSV exactly as in UTS Milestone 1 (cp1252, str)."""
    digest = verify_sha256(raw_csv_path) if verify else hashlib.sha256(raw_csv_path.read_bytes()).hexdigest()
    raw = pd.read_csv(
        raw_csv_path,
        encoding="cp1252",
        encoding_errors="replace",
        dtype=str,
        keep_default_na=False,
    )
    assert raw.columns.tolist() == ["SMSes", "Labels"], f"Unexpected columns: {raw.columns.tolist()}"
    raw.insert(0, "id_baris", np.arange(len(raw)))
    return raw, digest


def bersihkan(teks: str) -> str:
    """Normalize Unicode NFKC and collapse whitespace while preserving digits & punctuation."""
    return " ".join(unicodedata.normalize("NFKC", str(teks)).split())


def kunci_kelompok(teks: str) -> str:
    """Create pattern grouping key identical to UTS Milestone 1 (URL/email/digits normalized)."""
    teks = URL_PATTERN.sub("<url>", str(teks).casefold())
    teks = EMAIL_PATTERN.sub("<email>", teks)
    return re.sub(r"\d+", "<angka>", teks)


def run_full_preprocessing(
    raw_csv_path: Path,
    split_awal_csv_path: Path,
    out_dir: Path,
) -> Dict[str, pd.DataFrame]:
    """Reproduce exact UTS Milestone 1 cleaning and anti-leakage group split."""
    raw, digest = load_raw_dataset(raw_csv_path, verify=True)

    alasan = pd.Series("", index=raw.index)
    alasan.loc[~raw["Labels"].isin(["0", "1"])] = "label tidak valid"
    alasan.loc[raw["SMSes"].str.strip().eq("")] = "teks kosong"
    alasan.loc[raw["SMSes"].str.contains("\ufffd", regex=False)] = "decoding bermasalah"

    data = raw.loc[alasan.eq("")].copy()
    data["teks"] = data["SMSes"].map(bersihkan)
    data["label"] = data["Labels"].astype(int)
    data["kunci"] = data["teks"].str.casefold()

    konflik = data.groupby("kunci")["label"].nunique()
    mask_konflik = data["kunci"].isin(konflik[konflik > 1].index)
    alasan.loc[data.index[mask_konflik]] = "label bertentangan"
    data = data.loc[~mask_konflik].copy()

    duplikat = data.duplicated("kunci")
    alasan.loc[data.index[duplikat]] = "duplikat teks normalisasi"
    data = data.loc[~duplikat].reset_index(drop=True)
    assert data["teks"].str.len().gt(0).all(), "Empty text remained after cleaning."

    data["kelompok"] = (
        data["SMSes"]
        .map(kunci_kelompok)
        .str.replace("<angka>", "", regex=False)
        .str.replace(r"[^a-z]", "", regex=True)
    )

    verify_sha256(split_awal_csv_path, "dfb3cfdb3050e352e566e1eb9df79c14c0cbe2ca4b52901a3d78a784785889e5")
    split_awal = pd.read_csv(split_awal_csv_path, keep_default_na=False).set_index("id_baris")["split"]
    data["split"] = data["id_baris"].map(split_awal)
    assert data["split"].notna().all(), "Missing split assignment from pembagian_awal.csv."

    test = data.loc[data["split"].eq("test")].copy()
    lintas_test = ~data["split"].eq("test") & data["kelompok"].isin(set(test["kelompok"]))
    val = data.loc[data["split"].eq("validation") & ~lintas_test].copy()
    lintas_val = data["split"].eq("train") & data["kelompok"].isin(set(val["kelompok"]))
    karantina = data.loc[lintas_test | lintas_val].copy()

    data_final = data.loc[~(lintas_test | lintas_val)].copy()
    train = data_final.loc[data_final["split"].eq("train")].reset_index(drop=True)
    val = val.reset_index(drop=True)
    test = test.reset_index(drop=True)

    # Anti-leakage assertions
    for a, b in [(train, val), (train, test), (val, test)]:
        assert set(a["kelompok"]).isdisjoint(b["kelompok"]), "Group leakage detected!"
        assert set(a["kunci"]).isdisjoint(b["kunci"]), "Exact normalized text leakage detected!"

    assert len(train) == EXPECTED_SPLIT_COUNTS["train"], f"Train count mismatch: {len(train)}"
    assert len(val) == EXPECTED_SPLIT_COUNTS["validation"], f"Val count mismatch: {len(val)}"
    assert len(test) == EXPECTED_SPLIT_COUNTS["test"], f"Test count mismatch: {len(test)}"

    out_dir.mkdir(parents=True, exist_ok=True)
    audit = raw.loc[alasan.ne(""), ["id_baris", "SMSes", "Labels"]].assign(
        alasan=alasan[alasan.ne("")]
    )
    manifest = pd.concat(
        [d[["id_baris", "kelompok"]].assign(split=s) for s, d in [("train", train), ("validation", val), ("test", test)]],
        ignore_index=True,
    )

    karantina.to_csv(out_dir / "pola_lintas_split_dikeluarkan.csv", index=False, lineterminator="\r\n")
    audit.to_csv(out_dir / "baris_dikeluarkan.csv", index=False, lineterminator="\r\n")
    manifest.to_csv(out_dir / "pembagian_data.csv", index=False, lineterminator="\r\n")

    return {
        "raw": raw,
        "audit": audit,
        "karantina": karantina,
        "manifest": manifest,
        "train": train,
        "validation": val,
        "test": test,
        "sha256": digest,
        "alasan": alasan,
    }


def load_processed_splits(project_root: Path | None = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load verified train, validation, and test splits using raw CSV + processed manifest."""
    root = project_root or get_project_root()
    raw, _ = load_raw_dataset(root / "data" / "raw" / "super_sms_dataset.csv", verify=True)
    path = root / "data/processed/pembagian_data.csv"
    verify_sha256(path, "29ba3e8e595324deb49dce90e9254ab0b4e9e90652285bae3e82aa5f886c801b")
    manifest = pd.read_csv(path, keep_default_na=False)

    merged = manifest.merge(raw, on="id_baris", how="inner")
    assert len(merged) == len(manifest), "Manifest merge mismatch."

    merged["teks"] = merged["SMSes"].map(bersihkan)
    merged["label"] = merged["Labels"].astype(int)

    train = merged.loc[merged["split"].eq("train")].reset_index(drop=True)
    val = merged.loc[merged["split"].eq("validation")].reset_index(drop=True)
    test = merged.loc[merged["split"].eq("test")].reset_index(drop=True)

    assert len(train) == EXPECTED_SPLIT_COUNTS["train"], f"Train count mismatch: {len(train)}"
    assert len(val) == EXPECTED_SPLIT_COUNTS["validation"], f"Val count mismatch: {len(val)}"
    assert len(test) == EXPECTED_SPLIT_COUNTS["test"], f"Test count mismatch: {len(test)}"
    return train, val, test


def get_cv_folds(
    train_df: pd.DataFrame,
    n_splits: int = 3,
    seed: int = SEED,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Return deterministic StratifiedGroupKFold indices inside train."""
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    X_dummy = np.zeros(len(train_df), dtype=np.int8)
    y = train_df["label"].to_numpy()
    groups = train_df["kelompok"].to_numpy()
    return list(cv.split(X_dummy, y, groups=groups))


def _obfuscate_word(word: str, leet_map: Dict[str, str], max_subs: int, rng: np.random.Generator) -> str:
    eligible_idx = [i for i, ch in enumerate(word) if ch in leet_map]
    if not eligible_idx:
        return word
    n_sub = min(len(eligible_idx), max_subs)
    chosen = rng.choice(eligible_idx, size=n_sub, replace=False)
    chars = list(word)
    for idx in chosen:
        chars[idx] = leet_map[chars[idx]]
    return "".join(chars)


def generate_evasion_text(teks: str, level: str = "medium", rng: np.random.Generator | None = None) -> str:
    """Deterministically apply leetspeak substitution to alphabetic words >=4 chars.

    URLs, emails, pure numbers, currencies (e.g., £500), percentages (e.g., 40%),
    and times (e.g., 6:15) are left untouched.
    """
    assert level in ("light", "medium"), f"Unknown evasion level: {level}"
    if rng is None:
        rng = np.random.default_rng(SEED)

    if level == "light":
        leet_map = LEET_MAP_LIGHT
        word_prob = 0.30
        max_subs = 1
    else:
        leet_map = LEET_MAP_MEDIUM
        word_prob = 0.60
        max_subs = 2

    parts = WORD_TOKEN_RE.findall(str(teks))
    cand_indices = [
        i
        for i, p in enumerate(parts)
        if p.isalpha() and len(p) >= 4 and any(ch in leet_map for ch in p)
    ]

    if not cand_indices:
        return str(teks)

    selected = [i for i in cand_indices if rng.random() < word_prob]
    if not selected:
        selected = [int(rng.choice(cand_indices))]

    for i in selected:
        n_sub = 1 if level == "light" else int(rng.integers(1, max_subs + 1))
        parts[i] = _obfuscate_word(parts[i], leet_map, n_sub, rng)

    return "".join(parts)


def build_evasion_dataset(df: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Create paired clean / light-evasion / medium-evasion DataFrame deterministically."""
    rng_light = np.random.default_rng(seed + 101)
    rng_medium = np.random.default_rng(seed + 202)

    light_texts = [generate_evasion_text(t, level="light", rng=rng_light) for t in df["teks"]]
    medium_texts = [generate_evasion_text(t, level="medium", rng=rng_medium) for t in df["teks"]]

    out = pd.DataFrame(
        {
            "id_baris": df["id_baris"].to_numpy(),
            "label": df["label"].to_numpy(),
            "teks_clean": df["teks"].to_numpy(),
            "teks_evasion_light": light_texts,
            "teks_evasion_medium": medium_texts,
        }
    )
    out["changed_light"] = out["teks_clean"] != out["teks_evasion_light"]
    out["changed_medium"] = out["teks_clean"] != out["teks_evasion_medium"]
    return out


def make_pairs(frame, split, seed):
    """Hentikan eksekusi bila pasangan berbeda dari arsip A15."""
    path = get_project_root() / f"data/processed/evasion_{split}_pairs.csv"
    pairs = build_evasion_dataset(frame, seed)
    pairs.to_csv(path, index=False, lineterminator="\r\n")
    return read_pairs(split)


def read_pairs(split):
    digests = {
        "validation": "02e3217241dfa46cc8c2d906d811419cc80206a55546c12713f794e2baa2ef7c",
        "test": "bf34950eed8b3640452925207a6b5a1e255897f5ce1fab14d3e8a37d3a238fd6",
    }
    path = get_project_root() / f"data/processed/evasion_{split}_pairs.csv"
    verify_sha256(path, digests[split])
    return pd.read_csv(path, keep_default_na=False)
