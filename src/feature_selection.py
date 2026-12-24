"""Pilih satu konfigurasi bersama agar kedua kandidat menerima fitur yang sama."""
import pandas as pd


def ranking(scores):
    wide = scores.pivot(index="model", columns="level", values="macro_f1")
    wide["minimum"] = wide[["clean", "medium"]].min(axis=1)
    return wide.sort_values(["minimum", "clean"], ascending=False).reset_index()


def feature_ranking(ablation):
    rows = []
    for config, scores in ablation.groupby("config"):
        r = ranking(scores)
        assert len(r) == 2
        rows.append({"config": config, **dict(zip(r.model, r.minimum)),
                     "mean_minimum": r.minimum.mean()})
    # Urutan F0, F1, F2 memprioritaskan fitur paling sederhana saat seri.
    return pd.DataFrame(rows).sort_values(["mean_minimum", "config"], ascending=[False, True])
