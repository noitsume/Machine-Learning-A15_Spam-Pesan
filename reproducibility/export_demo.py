"""Ekspor satu berkas offline dari CSV notebook. Tidak menjalankan model."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "results/evaluation"


def export():
    payload = {}
    for key in ("original_metrics", "natural_subsets", "stress_by_seed", "stress_mean"):
        with (EVAL / (key + ".csv")).open(encoding="utf-8",newline="") as file:
            payload[key] = list(csv.DictReader(file))
    payload["info"] = json.loads((ROOT / "models/model_config.json").read_text())
    page = (ROOT / "reproducibility/demo_template.html.in").read_text(encoding="utf-8")
    js = json.dumps(payload, separators=(",", ":")).replace("<", r"\u003c")
    (ROOT / "reports/final_report/demo.html").write_text(page.replace("/*DATA*/null", js),encoding="utf-8")


if __name__ == "__main__":
    export()
