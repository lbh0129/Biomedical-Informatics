"""Reload every saved model and verify every test probability and reported metric."""
from pathlib import Path
import argparse
import hashlib
import json
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .data import ROOT, VIEWS, load_data, patient_split
from .models import fused_probability
from .experiment import metric


def replay(prepared, output):
    output = Path(output)
    frozen = json.loads((output / "frozen_selection.json").read_text())
    m, y, names, cohort = load_data(prepared)
    test = patient_split(y)["test"]
    if hashlib.sha256((Path(prepared) / "prepared_checksums.json").read_bytes()).hexdigest() != frozen["data_prepared_checksums_sha256"]:
        raise ValueError("Prepared dataset differs from frozen experiment")
    masks = {v: np.array(["CDH1" not in n.split("|")[0].split() for n in names[v]]) for v in VIEWS}
    probabilities = {}
    for name in list(frozen["feature_specs"]) + ["majority"]:
        path = output / "models" / (name + ".joblib")
        if hashlib.sha256(path.read_bytes()).hexdigest() != frozen["model_sha256"][path.name]:
            raise ValueError(f"Saved model changed: {name}")
        model = joblib.load(path)
        if list(model.classes_) != [0, 1]:
            raise ValueError("Class order changed")
        if name == "majority":
            x = np.zeros((len(test), 1))
        else:
            spec = frozen["feature_specs"][name]
            x = np.hstack([m[v][:, masks[v]] if spec.get("remove_CDH1", False) else m[v] for v in spec["views"]])[test]
            if model.named_steps["preprocess"].fit_row_count_ != frozen["training_rows"]:
                raise ValueError("Preprocessor training count differs from protocol")
        probabilities[name] = model.predict_proba(x)
    for name, spec in frozen["fusion_specs"].items():
        probabilities[name] = fused_probability([probabilities[p] for p in spec["members"]], spec["weights"])
    reference = pd.read_csv(output / "predictions.csv")
    metrics = pd.read_csv(output / "metrics.csv").set_index("model")
    for name, p in probabilities.items():
        rows = reference[reference.model == name]
        if rows.patient_id.tolist() != cohort.iloc[test].PATIENT_ID.tolist() or rows.true_label.tolist() != y[test].tolist():
            raise ValueError(f"Patient order or labels changed: {name}")
        np.testing.assert_allclose(p, rows[["p_IDC", "p_ILC"]].to_numpy(), atol=1e-12, rtol=1e-12)
        for key, score in metric(y[test], p.argmax(axis=1)).items():
            np.testing.assert_allclose(score, metrics.loc[name, key], atol=1e-12, rtol=1e-12)
    result = {"status": "passed", "models_verified": len(probabilities), "test_patients": len(test),
              "probabilities_verified": len(test) * len(probabilities) * 2, "absolute_tolerance": 1e-12,
              "saved_model_and_data_checksums": "passed"}
    (output / "replay_verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared", default=str(ROOT / "data/processed/tcga_brca_v1"))
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        replay(args.prepared, args.output)
