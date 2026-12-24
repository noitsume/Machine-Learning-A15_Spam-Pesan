"""Semua keputusan di sini memakai SMS validasi asli."""
def rank_features(scores):
    assert len(scores) == 9 and not scores.duplicated(["config", "model"]).any()
    table = scores.pivot(index="config", columns="model", values="macro_f1")
    assert table.shape == (3, 3) and not table.isna().any().any()
    table["mean_macro_f1"] = table.mean(axis=1)
    return table.reset_index().sort_values(["mean_macro_f1", "config"], ascending=[False, True])


def rank_models(scores):
    assert scores.config.nunique() == 1 and len(scores) == scores.model.nunique() == 3
    return scores.sort_values(["macro_f1", "fp", "model"], ascending=[False, True, True])
