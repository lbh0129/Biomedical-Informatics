"""Descriptive clinical-label consistency audit; does not refit or reselect models."""
from pathlib import Path
import argparse
import json
import pandas as pd
from .experiment import metric


def label_audit(prepared, output):
    output = Path(output)
    cohort = pd.read_csv(Path(prepared) / "cohort.csv")
    split = pd.read_csv(output / "splits.csv")
    expected = {"IDC": "Infiltrating Ductal Carcinoma", "ILC": "Infiltrating Lobular Carcinoma"}
    strict = cohort.TUMOR_TYPE.eq(cohort.ONCOTREE_CODE.map(expected))
    codes = cohort.groupby(["ONCOTREE_CODE", "TUMOR_TYPE"]).size()
    variants = set(cohort.loc[~strict, "SAMPLE_ID"])
    variant_split_counts = split[split.SAMPLE_ID.isin(variants)].groupby("split").size().to_dict()
    predictions = pd.read_csv(output / "predictions.csv")
    restricted = predictions[~predictions.sample_id.isin(variants)]
    rows = []
    for name, frame in restricted.groupby("model", sort=False):
        rows.append({"model": name, "strict_histology_test_n": len(frame), **metric(frame.true_label.to_numpy(), frame.predicted_label.to_numpy())})
    pd.DataFrame(rows).to_csv(output / "label_sensitivity.csv", index=False)
    summary = {"label_authority": "ONCOTREE_CODE as supplied; TUMOR_TYPE audited separately; no manual relabelling",
               "cross_tab": [{"oncotree_code": code, "tumor_type": tumor, "n": int(n)} for (code, tumor), n in codes.items()],
               "noncanonical_tumor_type_n": int((~strict).sum()),
               "variant_counts_by_split": {key: int(value) for key, value in variant_split_counts.items()},
               "sensitivity": "Frozen test predictions restricted to exact Infiltrating Ductal/Lobular Carcinoma text. No refitting, resplitting, threshold change or model reselection. This checks test-label variants, not retraining on a pure-histology population."}
    (output / "label_audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    label_audit(args.prepared, args.output)
