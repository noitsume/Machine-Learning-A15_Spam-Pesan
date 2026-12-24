"""Data loading, SHA-256 verification, anti-leakage preprocessing, and the two leakage checks."""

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
    "train": 46298,
    "validation": 9955,
    "test": 10032,
}

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
EMAIL_PATTERN = re.compile(r"\b[\w.+-]+@[\w.-]+\.\w+\b")

from .feature_engineering import normalisasi_leetspeak_terjaga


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
    """Ulangi pembagian UTS, lalu cegah irisan baru akibat normalisasi F1."""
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
    # Kedua pemeriksaan tidak memakai prediksi. Pertahankan seluruh ID test.
    normalized = data_final.teks.map(normalisasi_leetspeak_terjaga).str.lower()
    priority = data_final.split.map({"train": 1, "validation": 2, "test": 3})
    overlaps = priority < priority.groupby(normalized).transform("max")
    extra = data_final.loc[overlaps, ["id_baris", "split", "label"]].copy()
    extra["match_ids"] = [",".join(map(str, data_final.loc[(normalized == k) & ~overlaps, "id_baris"]))
                          for k in normalized[overlaps]]
    data_final = data_final.loc[~overlaps]
    # Dengan sumber ini setiap duplikat hasil normalisasi ada dalam kelompok CV yang sama.
    assert data_final.groupby(normalized.loc[data_final.index]).kelompok.nunique().max() == 1
    val = data_final.loc[data_final.split == "validation"]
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
    extra.to_csv(out_dir / "karantina_normalisasi.csv", index=False, lineterminator="\r\n")
    audit.to_csv(out_dir / "baris_dikeluarkan.csv", index=False, lineterminator="\r\n")
    manifest.to_csv(out_dir / "pembagian_data.csv", index=False, lineterminator="\r\n")

    return {
        "raw": raw,
        "audit": audit,
        "extra": extra,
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
    verify_sha256(path, "8d367a42e2387eaa5ae405d60895019ef7d0556cdfe3a27f1a09cd9afc15edc8")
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
