"""Gambar pendamping. Semua angka berasal dari keluaran notebook."""
import matplotlib.pyplot as plt
import numpy as np

INK, TEAL, RED = "#17304d", "#047569", "#ba442e"
plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 11, "axes.titleweight": "bold"})


def save(fig, path):
    fig.tight_layout(pad=1.5)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def eda(train, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    counts = train.label.value_counts().sort_index()
    bars = axes[0].barh(["Ham", "Spam"], counts, color=[INK, TEAL])
    axes[0].bar_label(bars, padding=4)
    axes[0].set_xlim(0, counts.max() * 1.25)
    axes[0].set_title("Gambar 1  •  SMS pada data latih", loc="left")
    for label, name, color in [(0, "Ham", INK), (1, "Spam", TEAL)]:
        length = train.loc[train.label == label, "teks"].str.len()
        axes[1].hist(length.clip(upper=300), bins=np.arange(0, 311, 10),
                     alpha=.72, label=name, color=color)
    axes[1].set(xlabel="Karakter per SMS (300+ di ujung kanan)", ylabel="Jumlah SMS")
    axes[1].legend(frameon=False)
    save(fig, path)


def robustness(scores, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, col, title in zip(axes, ["accuracy", "recall_spam"],
                              ["Akurasi seluruh SMS", "Recall spam"]):
        for (name, d), color in zip(scores.groupby("model", sort=False), [INK, RED, TEAL]):
            y = d.set_index("level").loc[["clean", "light", "medium"], col] * 100
            ax.plot(["Asli", "Ringan", "Sedang"], y, marker="o", linewidth=2.5,
                    label=name, color=color)
        ax.set_title(title)
        ax.set_ylabel("Persen")
        ax.grid(axis="y", alpha=.25)
        ax.legend(frameon=False, loc="lower left", fontsize=9)
    fig.suptitle("Gambar 2  •  Pesan yang sama, tiga kondisi ejaan", weight="bold")
    save(fig, path)


def confusion(scores, path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, level, title in zip(axes, ["clean", "medium"], ["Asli", "Samaran sedang"]):
        r = scores.loc[scores.level == level].iloc[0]
        ax.imshow([[0, 1], [1, 0]], cmap=plt.matplotlib.colors.ListedColormap(["#d9efeb", "#fee5de"]))
        for i, key in enumerate(["tn", "fp", "fn", "tp"]):
            ax.text(i % 2, i // 2, f"{key.upper()}\n{r[key]}", ha="center", va="center",
                    fontsize=14, weight="bold", color=RED if i in (1, 2) else TEAL)
        ax.set(xticks=[0, 1], xticklabels=["Ham", "Spam"], yticks=[0, 1],
               yticklabels=["Ham", "Spam"], xlabel="Prediksi", ylabel="Label asli", title=title)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle("Gambar 3  •  Kesalahan model akhir UAS pada data uji", weight="bold")
    save(fig, path)
