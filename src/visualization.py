"""Consistent publication-quality visualization helpers for IF2116-ML-Project-A15."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
)

matplotlib.rcParams["figure.dpi"] = 150
matplotlib.rcParams["axes.grid"] = True
matplotlib.rcParams["grid.alpha"] = 0.25
matplotlib.rcParams["font.size"] = 9.5

COLOR_HAM = "#2878a0"
COLOR_SPAM = "#db8b32"
COLOR_LGBM = "#2a9d8f"
COLOR_CNB = "#e76f51"
COLOR_ACCENT = "#457b9d"
COLOR_MUTED = "#6c757d"


def _save_fig(fig: plt.Figure, out_path: Path | None) -> plt.Figure:
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight", dpi=150)
    return fig


def plot_eda_overview(eda_df: pd.DataFrame, out_path: Path | None = None) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    counts = eda_df["kelas"].value_counts().reindex(["Ham", "Spam"])
    bars = axes[0].bar(counts.index, counts.values, color=[COLOR_HAM, COLOR_SPAM])
    axes[0].set(title="Distribusi Kelas (Train)", ylabel="Jumlah SMS", xlabel="Kelas")
    for b in bars:
        h = b.get_height()
        pct = h / counts.sum() * 100
        axes[0].text(b.get_x() + b.get_width() / 2, h, f"{int(h):,}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=8.5)

    p99 = eda_df["len_char"].quantile(0.99)
    for kls, col in [("Ham", COLOR_HAM), ("Spam", COLOR_SPAM)]:
        axes[1].hist(eda_df.loc[eda_df["kelas"].eq(kls), "len_char"].clip(upper=p99), bins=35, alpha=0.6, label=kls, color=col)
    axes[1].set(title="Panjang Karakter (≤ Persentil 99)", xlabel="Jumlah karakter", ylabel="Frekuensi")
    axes[1].legend()

    w99 = eda_df["len_word"].quantile(0.99)
    for kls, col in [("Ham", COLOR_HAM), ("Spam", COLOR_SPAM)]:
        axes[2].hist(eda_df.loc[eda_df["kelas"].eq(kls), "len_word"].clip(upper=w99), bins=30, alpha=0.6, label=kls, color=col)
    axes[2].set(title="Jumlah Kata per SMS (≤ Persentil 99)", xlabel="Jumlah kata", ylabel="Frekuensi")
    axes[2].legend()

    fig.suptitle("Gambar 1. Distribusi Kelas dan Panjang SMS pada Data Train", y=1.03, fontweight="bold")
    fig.tight_layout()
    return _save_fig(fig, out_path)


def plot_zipf_curve(freqs: np.ndarray, hapax_ratio: float, out_path: Path | None = None) -> plt.Figure:
    ranks = np.arange(1, len(freqs) + 1)
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.loglog(ranks, freqs, color=COLOR_ACCENT, linewidth=1.8, label="Distribusi kata aktual (Train)")
    ideal = freqs[0] / ranks
    ax.loglog(ranks, ideal, "--", color=COLOR_MUTED, linewidth=1.3, label="Acuan Hukum Zipf (1/rank)")
    ax.set(
        title=f"Gambar 2. Kurva Hukum Zipf Kosakata Train (Hapax Legomena: {hapax_ratio:.1f}%)",
        xlabel="Peringkat kata (skala log)",
        ylabel="Frekuensi kemunculan (skala log)",
    )
    ax.legend()
    fig.tight_layout()
    return _save_fig(fig, out_path)


def plot_lexical_eda(eda_df: pd.DataFrame, out_path: Path | None = None) -> plt.Figure:
    feats = [
        ("has_url", "Mengandung URL (%)"),
        ("has_currency_or_pct", "Simbol $,£,€,% (%)"),
        ("has_alnum_mixed", "Token Campur Huruf-Angka (%)"),
        ("has_excl", "Mengandung '!' (%)"),
    ]
    ham_vals = [eda_df.loc[eda_df["kelas"].eq("Ham"), c].mean() * 100 for c, _ in feats]
    spam_vals = [eda_df.loc[eda_df["kelas"].eq("Spam"), c].mean() * 100 for c, _ in feats]
    labels = [lbl for _, lbl in feats]

    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(9, 4.5))
    b1 = ax.bar(x - w / 2, ham_vals, w, label="Ham", color=COLOR_HAM)
    b2 = ax.bar(x + w / 2, spam_vals, w, label="Spam", color=COLOR_SPAM)
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set(title="Gambar 3. Proporsi Ciri Leksikal & Pola Penyamaran pada Ham vs Spam (Train)", ylabel="Persentase SMS (%)")
    ax.legend()
    fig.tight_layout()
    return _save_fig(fig, out_path)


def plot_ablation_bar(ablation_df: pd.DataFrame, out_path: Path | None = None) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=False)
    for ax, model_name, col in zip(axes, ablation_df["Model"].unique(), [COLOR_CNB, COLOR_LGBM]):
        sub = ablation_df.loc[ablation_df["Model"].eq(model_name)]
        x = np.arange(len(sub))
        w = 0.35
        b1 = ax.bar(x - w / 2, sub["Clean_Macro_F1"], w, label="Clean Val", color=col)
        b2 = ax.bar(x + w / 2, sub["Medium_Macro_F1"], w, label="Medium Evasion Val", color=COLOR_SPAM, alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(sub["Config"])
        ymin = max(0.80, float(min(sub["Clean_Macro_F1"].min(), sub["Medium_Macro_F1"].min())) - 0.025)
        ax.set_ylim(ymin, 1.005)
        for bars in (b1, b2):
            for b in bars:
                h = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, h, f"{h:.4f}", ha="center", va="bottom", fontsize=7.5, rotation=0)
        ax.set(title=model_name, ylabel="Macro-F1 (Validation)")
        ax.legend(loc="lower right")
    fig.suptitle("Gambar 4. Studi Ablation Feature Engineering (Clean vs Medium Evasion)", y=1.03, fontweight="bold")
    fig.tight_layout()
    return _save_fig(fig, out_path)


def plot_evasion_comparison(ablation_df: pd.DataFrame, out_path: Path | None = None) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, model_name, col in zip(axes, ablation_df["Model"].unique(), [COLOR_CNB, COLOR_LGBM]):
        sub = ablation_df.loc[ablation_df["Model"].eq(model_name)]
        x = np.arange(len(sub))
        w = 0.35
        b1 = ax.bar(x - w / 2, sub["Flip_Spam_to_Ham_Medium"] * 100, w, label="Flip Spam→Ham (%)", color=COLOR_SPAM)
        b2 = ax.bar(x + w / 2, sub["Flip_Ham_to_Spam_Medium"] * 100, w, label="Flip Ham→Spam (%)", color=COLOR_HAM)
        for bars in (b1, b2):
            for b in bars:
                h = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, h, f"{h:.2f}%", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(sub["Config"])
        ax.set(title=f"{model_name} — Flip Rate Medium Evasion", ylabel="Persentase Prediksi Berubah (%)")
        ax.legend()
    fig.suptitle("Gambar 5. Dampak Normalisasi Leetspeak Terjaga terhadap Flip Rate Evasion", y=1.03, fontweight="bold")
    fig.tight_layout()
    return _save_fig(fig, out_path)


def plot_feature_selection_chi2(fs_df: pd.DataFrame, out_path: Path | None = None) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.3))
    for model_name, col in zip(fs_df["Model"].unique(), [COLOR_CNB, COLOR_LGBM]):
        sub = fs_df.loc[fs_df["Model"].eq(model_name)]
        axes[0].plot(sub["k_chi2"].astype(str), sub["Val_Macro_F1"], "o-", label=f"{model_name} (Val)", color=col, linewidth=2)
        axes[0].plot(sub["k_chi2"].astype(str), sub["CV_Macro_F1_mean"], "s--", label=f"{model_name} (CV)", color=col, alpha=0.6)
        axes[1].plot(sub["k_chi2"].astype(str), sub["Detik_fit_train"], "o-", label=model_name, color=col, linewidth=2)
    axes[0].set(title="Macro-F1 vs Jumlah Fitur Chi-Square (k)", xlabel="Nilai k SelectKBest(chi2)", ylabel="Macro-F1")
    axes[0].legend(fontsize=8)
    axes[1].set(title="Waktu Latih Train vs Nilai k", xlabel="Nilai k SelectKBest(chi2)", ylabel="Detik")
    axes[1].legend(fontsize=8)
    fig.suptitle("Gambar 6. Analisis Feature Selection SelectKBest (Chi-Square)", y=1.03, fontweight="bold")
    fig.tight_layout()
    return _save_fig(fig, out_path)


def plot_optuna_history(cnb_trials: pd.DataFrame, lgb_trials: pd.DataFrame, out_path: Path | None = None) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.3))
    for ax, df, title, col in [
        (axes[0], cnb_trials, "ComplementNB (10 acak, 10 TPE)", COLOR_CNB),
        (axes[1], lgb_trials, "LightGBM (8 acak)", COLOR_LGBM),
    ]:
        ok = df.loc[df["state"] == "COMPLETE"].sort_values("number")
        ax.scatter(ok["number"], ok["value"], color=col, alpha=0.65, label="Skor percobaan")
        ax.plot(ok["number"], ok["value"].cummax(), color="#1d3557", linewidth=2, label="Terbaik sejauh ini")
        ax.set(title=title, xlabel="Nomor percobaan", ylabel="Rata-rata Macro-F1 (3 fold)")
        ax.set_xticks(ok["number"])
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, frameon=False)
    fig.suptitle("Gambar 7. Riwayat pencarian hiperparameter dengan Optuna", y=1.03, fontweight="bold")
    fig.tight_layout()
    return _save_fig(fig, out_path)


def plot_reliability_diagrams(
    y_true: np.ndarray,
    curves: List[Tuple[str, np.ndarray, float, str]],
    title: str = "Gambar 8. Reliability Diagram (Kalibrasi Probabilitas pada Validation)",
    out_path: Path | None = None,
) -> plt.Figure:
    n_models = len(curves)
    cols = min(2, n_models)
    rows = int(np.ceil(n_models / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(6.3 * cols, 4.6 * rows), squeeze=False)
    for ax, (name, proba, brier, color) in zip(axes.flat, curves):
        frac_pos, mean_pred = calibration_curve(y_true, proba, n_bins=10, strategy="quantile")
        ax.plot([0, 1], [0, 1], "--", color=COLOR_MUTED, label="Kalibrasi sempurna")
        ax.plot(mean_pred, frac_pos, "o-", color=color, linewidth=2, label=f"{name}\n(Brier={brier:.5f})")
        ax.set(title=name, xlabel="Probabilitas prediksi rata-rata", ylabel="Fraksi spam aktual", xlim=(0, 1), ylim=(0, 1))
        ax.legend(fontsize=8)
    for ax in axes.flat[n_models:]:
        ax.set_visible(False)
    fig.suptitle(title, y=1.02, fontweight="bold")
    fig.tight_layout()
    return _save_fig(fig, out_path)


def plot_roc_pr_curves(
    y_true: np.ndarray,
    models_proba: List[Tuple[str, np.ndarray, str]],
    title: str = "Gambar 9. Kurva ROC dan Precision-Recall pada Validation Set",
    out_path: Path | None = None,
) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for name, proba, color in models_proba:
        RocCurveDisplay.from_predictions(y_true, proba, name=name, ax=axes[0], color=color)
        PrecisionRecallDisplay.from_predictions(y_true, proba, name=name, ax=axes[1], color=color)
    axes[0].plot([0, 1], [0, 1], "--", color=COLOR_MUTED, linewidth=1)
    axes[0].set(title="ROC Curve (TPR vs FPR)")
    axes[1].set(title="Precision-Recall Curve (Fokus Kelas Spam)")
    fig.suptitle(title, y=1.02, fontweight="bold")
    fig.tight_layout()
    return _save_fig(fig, out_path)


def plot_threshold_cost_curve(
    sweep_df: pd.DataFrame,
    selected_threshold: float,
    model_name: str,
    fp_cost: float,
    fn_cost: float,
    out_path: Path | None = None,
) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.5))
    axes[0].plot(sweep_df["threshold"], sweep_df["Macro_F1"], label="Macro-F1", color=COLOR_LGBM, linewidth=2)
    axes[0].plot(sweep_df["threshold"], sweep_df["Precision_Spam"], label="Precision Spam", color=COLOR_HAM, linestyle="--")
    axes[0].plot(sweep_df["threshold"], sweep_df["Recall_Spam"], label="Recall Spam", color=COLOR_SPAM, linestyle="-.")
    axes[0].axvline(selected_threshold, color="#d62828", linestyle=":", linewidth=1.8, label=f"Threshold terpilih = {selected_threshold:.2f}")
    axes[0].axvline(0.50, color=COLOR_MUTED, linestyle="--", linewidth=1, label="Default = 0,50")
    axes[0].set(title=f"{model_name} — Metrik vs Threshold", xlabel="Decision Threshold", ylabel="Skor")
    axes[0].legend(fontsize=8)

    axes[1].plot(sweep_df["threshold"], sweep_df["Expected_Cost"], label=f"Expected Cost (FP={fp_cost:.0f}, FN={fn_cost:.0f})", color="#d62828", linewidth=2)
    axes[1].axvline(selected_threshold, color="#d62828", linestyle=":", linewidth=1.8, label=f"Minimum cost @ {selected_threshold:.2f}")
    axes[1].axvline(0.50, color=COLOR_MUTED, linestyle="--", linewidth=1, label="Default = 0,50")
    axes[1].set(title="Expected Cost per SMS vs Threshold", xlabel="Decision Threshold", ylabel="Expected Cost")
    axes[1].legend(fontsize=8)

    fig.suptitle("Gambar 10. Analisis Decision Threshold & Cost-Sensitive Classification (Validation)", y=1.03, fontweight="bold")
    fig.tight_layout()
    return _save_fig(fig, out_path)


def plot_learning_curve_fig(
    lc_df: pd.DataFrame,
    model_name: str,
    out_path: Path | None = None,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 4.6))
    x = lc_df["train_size"]
    for prefix, label, col in [("train", "Train Macro-F1", COLOR_HAM), ("cv", "Validasi CV Macro-F1", COLOR_SPAM)]:
        mean = lc_df[f"{prefix}_mean"]
        std = lc_df[f"{prefix}_std"]
        ax.plot(x, mean, "o-", color=col, linewidth=2, label=label)
        ax.fill_between(x, mean - std, mean + std, color=col, alpha=0.15)
    ax.set(
        title=f"Gambar 11. Learning Curve — {model_name}",
        xlabel="Jumlah SMS latih per fold",
        ylabel="Macro-F1",
    )
    ax.legend()
    fig.tight_layout()
    return _save_fig(fig, out_path)


def plot_confusion_matrix_fig(
    y_true: np.ndarray,
    preds_list: List[Tuple[str, np.ndarray]],
    title: str,
    out_path: Path | None = None,
) -> plt.Figure:
    fig, axes = plt.subplots(1, len(preds_list), figsize=(5.2 * len(preds_list), 4.2), squeeze=False)
    for ax, (label, y_pred) in zip(axes.flat, preds_list):
        ConfusionMatrixDisplay.from_predictions(
            y_true,
            y_pred,
            labels=[0, 1],
            display_labels=["Ham", "Spam"],
            cmap="Blues",
            colorbar=False,
            ax=ax,
        )
        ax.set(title=label, xlabel="Prediksi", ylabel="Label Asli")
    fig.suptitle(title, y=1.03, fontweight="bold")
    fig.tight_layout()
    return _save_fig(fig, out_path)


def plot_shap_global_bar(global_df: pd.DataFrame, out_path: Path | None = None) -> plt.Figure:
    df = global_df.sort_values("mean_abs_shap", ascending=True)
    colors = [COLOR_SPAM if v >= 0 else COLOR_HAM for v in df["mean_shap"]]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(df["feature"].astype(str), df["mean_abs_shap"], color=colors)
    ax.set(
        title="Gambar 14. Top-20 Fitur Global Berdasarkan Mean |TreeSHAP| (Test Sample)\n(Oranye: rata-rata mendorong Spam · Biru: rata-rata mendorong Ham)",
        xlabel="Mean |SHAP value| (dampak pada log-odds)",
        ylabel="Fitur",
    )
    fig.tight_layout()
    return _save_fig(fig, out_path)


def plot_group_permutation_importance(
    group_df: pd.DataFrame,
    lex_df: pd.DataFrame,
    out_path: Path | None = None,
) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    g = group_df.sort_values("f1_macro_drop_mean", ascending=True)
    axes[0].barh(g["Group"], g["f1_macro_drop_mean"], xerr=g["f1_macro_drop_std"], color=COLOR_LGBM, capsize=3)
    axes[0].set(title="Permutation Importance per Kelompok Fitur", xlabel="Penurunan Macro-F1 saat diacak")

    l = lex_df.sort_values("f1_macro_drop_mean", ascending=True)
    axes[1].barh(l["Feature"], l["f1_macro_drop_mean"], xerr=l["f1_macro_drop_std"], color=COLOR_ACCENT, capsize=3)
    axes[1].set(title="Permutation Importance — 10 Fitur Leksikal", xlabel="Penurunan Macro-F1 saat diacak")

    fig.suptitle("Gambar 15. Analisis Permutation Feature Importance (Test Set)", y=1.03, fontweight="bold")
    fig.tight_layout()
    return _save_fig(fig, out_path)


def plot_shap_local_cases(cases: List[Dict], out_path: Path | None = None) -> plt.Figure:
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))
    for ax, case in zip(axes.flat, cases):
        df = case["top_df"].sort_values("abs_shap", ascending=True)
        colors = [COLOR_SPAM if v >= 0 else COLOR_HAM for v in df["shap_value"]]
        ax.barh(df["feature"].astype(str), df["shap_value"], color=colors)
        ax.axvline(0, color="#222", linewidth=0.9)
        ax.set(
            title=f"{case['tag']} | Asli: {case['true_label']} · Pred: {case['pred_label']} (P={case['proba']:.3f})\n\"{case['snippet']}\"",
            xlabel="Kontribusi TreeSHAP (log-odds)",
        )
        ax.title.set_fontsize(8.5)
    fig.suptitle("Gambar 16. Penjelasan Lokal TreeSHAP pada 4 Kasus Nyata Test Set (TP, TN, FP, FN)", y=1.02, fontweight="bold")
    fig.tight_layout()
    return _save_fig(fig, out_path)


def plot_counterfactual_leetspeak(cf_df: pd.DataFrame, out_path: Path | None = None) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    labels = [f"{r['Kasus']}" for _, r in cf_df.iterrows()]
    y = np.arange(len(labels))
    h = 0.36
    ax.barh(y + h / 2, cf_df["Proba_Tanpa_Norm"], h, label="Tanpa Normalisasi Leetspeak", color=COLOR_CNB)
    ax.barh(y - h / 2, cf_df["Proba_Dengan_Norm"], h, label="Dengan Normalisasi Leetspeak Terjaga (Model Final)", color=COLOR_LGBM)
    ax.axvline(cf_df["Threshold"].iloc[0], color="#d62828", linestyle=":", linewidth=1.8, label=f"Threshold ({cf_df['Threshold'].iloc[0]:.2f})")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set(xlim=(0, 1.05), xlabel="Probabilitas Spam", title="Gambar 17. Uji Counterfactual Ejaan Samaran: Sebelum vs Sesudah Normalisasi Terjaga")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _save_fig(fig, out_path)


def plot_error_categories(pattern_df: pd.DataFrame, out_path: Path | None = None) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, etype, col in [(axes[0], "FP", COLOR_HAM), (axes[1], "FN", COLOR_SPAM)]:
        sub = pattern_df.loc[pattern_df["Jenis_Error"].eq(etype)].sort_values("Jumlah", ascending=True)
        ax.barh(sub["Pola"], sub["Jumlah"], color=col)
        for i, (_, r) in enumerate(sub.iterrows()):
            ax.text(r["Jumlah"], i, f"  {int(r['Jumlah'])} ({r['Persen_dalam_jenis']:.1f}%)", va="center", fontsize=8)
        ax.set(title=f"Pola Kesalahan {etype} ({'Ham→Spam' if etype=='FP' else 'Spam→Ham'})", xlabel="Jumlah SMS")
    fig.suptitle("Gambar 18. Distribusi Pola Kesalahan FP dan FN pada 10.032 SMS Test", y=1.03, fontweight="bold")
    fig.tight_layout()
    return _save_fig(fig, out_path)
