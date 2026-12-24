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


def original_figure(scores, path):
    from matplotlib.colors import ListedColormap
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4))
    for ax, row in zip(axes, scores.itertuples()):
        ax.imshow([[0,1],[1,0]], cmap=ListedColormap(["#d9efeb", "#fee5de"]))
        for i, key in enumerate(["tn", "fp", "fn", "tp"]):
            ax.text(i%2, i//2, f"{key.upper()}\n{getattr(row,key):,}".replace(",", "."),
                    ha="center", va="center", fontsize=14, weight="bold",
                    color=RED if i in (1,2) else TEAL)
        ax.set(xticks=[0,1], xticklabels=["Ham", "Spam"], yticks=[0,1],
               yticklabels=["Ham", "Spam"], xlabel="Prediksi", ylabel="Label asli")
        ax.set_title(f"{row.model}   ·   {row.accuracy:.2%}".replace(".", ","))
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle("Gambar 2   •   Hasil klasifikasi pada 10.032 SMS asli", weight="bold", size=15)
    save(fig,path)


def stress_figure(summary, path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.3))
    names = ["LinearSVC", "ComplementNB", "LightGBM"]
    labels = ["Angka", "Tukar huruf", "Sisipan titik", "Campuran"]
    order = ["digit", "swap", "dot", "mixed"]
    for ax, metric, title in zip(axes, ["fn","fp"], ["Spam lolos (FN)", "Ham salah blokir (FP)"]):
        for i, (name,color) in enumerate(zip(names,[INK,"#9a571d",TEAL])):
            series = summary[summary.model == name].set_index("condition").loc[order,metric]
            bars = ax.barh(np.arange(4)+(i-1)*0.24, series, height=.205, color=color, label=name)
            ax.bar_label(bars, labels=[f"{y:.1f}".replace(".",",") for y in series], padding=4, fontsize=9)
        ax.set_yticks(np.arange(4),labels)
        ax.invert_yaxis()
        ax.set_xlim(0,summary[metric].max()*1.22+1)
        ax.set_title(title)
        ax.grid(axis="x",alpha=.18)
        ax.set_axisbelow(True)
    axes[0].legend(ncol=3,frameon=False,loc="upper left",bbox_to_anchor=(0,-.08),fontsize=10)
    fig.suptitle("Gambar 3   •   Rata-rata jumlah kesalahan per pengulangan pada 10.032 SMS",weight="bold",size=14)
    save(fig,path)
