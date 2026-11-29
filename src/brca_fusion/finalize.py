"""Regenerate presentation artifacts without changing any fitted model or score."""
from pathlib import Path
import argparse
import json
import joblib
import pandas as pd
from threadpoolctl import threadpool_limits
from .data import ROOT, load_data, patient_split
from .plots import create_figures
from .report import write_report


def finalize(prepared, output):
    output = Path(output)
    frozen = json.loads((output / "frozen_selection.json").read_text())
    matrices, y, names, cohort = load_data(prepared)
    biology = {"ranking": pd.read_csv(output / "feature_importance.csv"), "enrichment": pd.read_csv(output / "reactome_enrichment_all.csv"),
               "metadata": json.loads((output / "biological_analysis.json").read_text())}
    create_figures(output, pd.read_csv(output / "metrics.csv"), json.loads((output / "per_class_metrics.json").read_text()),
                   frozen["validation_champion"], matrices, names, y, patient_split(y),
                   joblib.load(output / "models/early_lr.joblib"), biology)
    write_report(output)
    print("Presentation artifacts regenerated; metrics and trained models unchanged")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared", default=str(ROOT / "data/processed/tcga_brca_v1"))
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        finalize(args.prepared, args.output)
