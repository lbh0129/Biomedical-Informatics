"""One patient split, validation-frozen models and a separate final test phase."""
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
import warnings
import joblib
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
from .data import ROOT, LABELS, VIEWS, load_data, patient_split, row_hashes
from .models import configurations, make_model, fit_model, fused_probability

PRIMARY = ["majority", *[f"{v}_{kind}" for kind in ("lr", "xgb") for v in VIEWS],
           "early_lr", "early_xgb", "late_equal", "late_weighted"]


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def metric(y, pred):
    cm = np.bincount(2 * np.asarray(y, dtype=int) + np.asarray(pred, dtype=int), minlength=4).reshape(2, 2)
    tp, support, predicted = np.diag(cm).astype(float), cm.sum(axis=1), cm.sum(axis=0)
    f1 = np.divide(2 * tp, support + predicted, out=np.zeros(2), where=(support + predicted) > 0)
    recall = np.divide(tp, support, out=np.zeros(2), where=support > 0)
    return {"accuracy": float(tp.sum() / cm.sum()), "macro_f1": float(f1.mean()),
            "balanced_accuracy": float(recall.mean()), "weighted_f1": float(np.average(f1, weights=support))}


def bootstrap_indices(y, repeats, seed):
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(y == c) for c in range(2)]
    return [np.concatenate([rng.choice(g, len(g), replace=True) for g in groups]) for _ in range(repeats)]


def run(prepared, output, repeats=1000, cv=True):
    start_time = time.perf_counter()
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Use a new output directory: {output}")
    output.mkdir(parents=True)
    (output / "models").mkdir()
    config = json.loads((ROOT / "configs/tcga_brca_histology.json").read_text())
    assert config["seed"] == 2026 and config["patient_split"] == [.6, .2, .2]
    assert config["lr_grid"]["k_per_view"] == [50, 150] and config["lr_grid"]["C"] == [.01, .1, 1.]
    assert config["xgb_grid"]["max_depth"] == [2, 3, 4] and config["max_feature_missing_train"] == .2
    save_json(output / "protocol.json", {**config, "bootstrap_repeats": repeats, "cv_enabled": cv})
    m, y, names, cohort = load_data(prepared)
    splits = patient_split(y)
    train, val, test = splits["train"], splits["validation"], splits["test"]
    groups = {part: set(cohort.iloc[idx].PATIENT_ID) for part, idx in splits.items()}
    for a, b in combinations(splits, 2):
        if groups[a] & groups[b]:
            raise ValueError(f"Patient leakage: {a}/{b}")
        for view in ("mRNA", "RPPA"):
            if set(row_hashes(m[view][splits[a]])) & set(row_hashes(m[view][splits[b]])):
                raise ValueError(f"Duplicated continuous molecular profiles: {view}/{a}/{b}")
    split_frame = pd.concat([cohort.iloc[idx].assign(split=part, prepared_row_0based=idx) for part, idx in splits.items()])
    split_frame.to_csv(output / "splits.csv", index=False)
    audit = json.loads((Path(prepared) / "data_audit.json").read_text())
    audit["split_counts"] = {part: {"n": len(idx), "IDC": int((y[idx] == 0).sum()), "ILC": int((y[idx] == 1).sum())} for part, idx in splits.items()}
    audit["patient_overlap_train_validation_test"] = 0
    audit["continuous_profile_overlap_train_validation_test"] = 0
    audit["split_seed"] = 2026
    save_json(output / "data_audit.json", audit)
    print(f"Cohort {len(y)} patients; {audit['split_counts']}", flush=True)
    specs = {f"{v}_{kind}": {"views": [v], "kind": kind} for kind in ("lr", "xgb") for v in VIEWS}
    specs.update({"early_lr": {"views": VIEWS, "kind": "lr"}, "early_xgb": {"views": VIEWS, "kind": "xgb"},
                  "early_no_CDH1": {"views": VIEWS, "kind": "lr", "remove_CDH1": True}})
    for removed_view in VIEWS:
        specs[f"early_without_{removed_view}"] = {"views": [v for v in VIEWS if v != removed_view], "kind": "lr"}
    masks = {v: np.array(["CDH1" not in n.split("|")[0].split() for n in names[v]]) for v in VIEWS}
    save_json(output / "cdh1_ablation.json", {"removed_features": {v: names[v][~masks[v]].tolist() for v in VIEWS},
              "reason": "Pathologic ILC diagnosis may involve E-cadherin IHC; sensitivity to the corresponding diagnostic-marker axis is prespecified."})

    def matrix(spec):
        blocks = [m[v][:, masks[v]] if spec.get("remove_CDH1", False) else m[v] for v in spec["views"]]
        return np.hstack(blocks), [x.shape[1] for x in blocks]

    models, selected, val_probs, search_rows = {}, {}, {}, []
    # No test samples or labels are used in fitting, feature filtering or model choice.
    for name, spec in specs.items():
        all_x, sizes = matrix(spec)
        best = -1.
        for candidate in configurations(spec["kind"]):
            tick = time.perf_counter()
            model = fit_model(make_model(sizes, spec["views"], spec["kind"], candidate), all_x[train], y[train], spec["kind"])
            probabilities = model.predict_proba(all_x[val])
            scores = metric(y[val], probabilities.argmax(axis=1))
            search_rows.append({"model": name, "config": json.dumps(candidate, sort_keys=True), **scores, "fit_seconds": time.perf_counter() - tick})
            if scores["macro_f1"] > best:
                models[name], selected[name], val_probs[name], best = model, candidate, probabilities, scores["macro_f1"]
        joblib.dump(models[name], output / "models" / (name + ".joblib"))
        print(f"Selected {name}: val Macro-F1={best:.4f} {selected[name]}", flush=True)
    pd.DataFrame(search_rows).to_csv(output / "validation_search.csv", index=False)
    all_x, sizes = matrix(specs["early_lr"])
    shuffled_y = np.random.default_rng(2026).permutation(y[train])
    models["shuffled_labels"] = fit_model(make_model(sizes, VIEWS, "lr", selected["early_lr"]), all_x[train], shuffled_y, "lr")
    specs["shuffled_labels"] = {"views": VIEWS, "kind": "lr"}
    selected["shuffled_labels"] = selected["early_lr"]
    val_probs["shuffled_labels"] = models["shuffled_labels"].predict_proba(all_x[val])
    joblib.dump(models["shuffled_labels"], output / "models/shuffled_labels.joblib")
    models["majority"] = DummyClassifier(strategy="most_frequent").fit(np.zeros((len(train), 1)), y[train])
    val_probs["majority"] = models["majority"].predict_proba(np.zeros((len(val), 1)))
    joblib.dump(models["majority"], output / "models/majority.joblib")
    fusion_specs = {"late_equal": {"members": [f"{v}_lr" for v in VIEWS], "weights": [1., 1., 1.]}}
    fusion_specs["late_weighted"] = {"members": [f"{v}_lr" for v in VIEWS], "weights": [metric(y[val], val_probs[f"{v}_lr"].argmax(axis=1))["macro_f1"] for v in VIEWS]}
    for pair in combinations(VIEWS, 2):
        fusion_specs["late_" + "_".join(pair)] = {"members": [f"{v}_lr" for v in pair], "weights": [1., 1.]}
    for name, spec in fusion_specs.items():
        val_probs[name] = fused_probability([val_probs[p] for p in spec["members"]], spec["weights"])
    validation = {name: metric(y[val], p.argmax(axis=1)) for name, p in val_probs.items()}
    champion = max(PRIMARY, key=lambda name: validation[name]["macro_f1"])
    frozen = {"selected_parameters": selected, "feature_specs": specs, "fusion_specs": fusion_specs,
              "primary_models": PRIMARY, "validation_metrics": validation, "validation_champion": champion,
              "test_evaluated_at_freeze": False, "frozen_utc": datetime.now(timezone.utc).isoformat(), "refit_on_validation": False,
              "data_prepared_checksums_sha256": hashlib.sha256((Path(prepared) / "prepared_checksums.json").read_bytes()).hexdigest()}
    frozen["model_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((output / "models").glob("*.joblib"))}
    frozen["training_rows"] = len(train)
    frozen["class_order"] = [0, 1]
    save_json(output / "frozen_selection.json", frozen)
    print(f"FROZEN BEFORE TEST: {champion}", flush=True)
    # Final test phase. Evaluate every frozen method; results never change choices.
    test_probs = {}
    for name, model in models.items():
        x = np.zeros((len(test), 1)) if name == "majority" else matrix(specs[name])[0][test]
        test_probs[name] = model.predict_proba(x)
    for name, spec in fusion_specs.items():
        test_probs[name] = fused_probability([test_probs[p] for p in spec["members"]], spec["weights"])
    y_test = y[test]
    boot = bootstrap_indices(y_test, repeats, 2027)
    result_rows, prediction_rows, reports, cm_rows = [], [], {}, []
    for name, probabilities in test_probs.items():
        pred = probabilities.argmax(axis=1)
        scores = metric(y_test, pred)
        resampled = [metric(y_test[ix], pred[ix]) for ix in boot]
        ci = {f"{key}_ci_{edge}": float(np.quantile([s[key] for s in resampled], quantile)) for key in scores
              for edge, quantile in [("low", .025), ("high", .975)]}
        result_rows.append({"model": name, "role": "primary" if name in PRIMARY else "ablation_or_control",
                            "validation_macro_f1": validation[name]["macro_f1"], **scores, **ci,
                            "roc_auc": float(roc_auc_score(y_test, probabilities[:, 1]))})
        reports[name] = classification_report(y_test, pred, labels=[0, 1], target_names=LABELS, output_dict=True, zero_division=0)
        cm = confusion_matrix(y_test, pred, labels=[0, 1])
        for c in range(2):
            for d in range(2):
                cm_rows.append({"model": name, "true_class": LABELS[c], "predicted_class": LABELS[d], "count": int(cm[c, d])})
        for j, i in enumerate(test):
            prediction_rows.append({"model": name, "patient_id": cohort.iloc[i].PATIENT_ID, "sample_id": cohort.iloc[i].SAMPLE_ID,
                                    "true_label": int(y_test[j]), "predicted_label": int(pred[j]), "p_IDC": float(probabilities[j, 0]), "p_ILC": float(probabilities[j, 1])})
        print(f"TEST {name}: ACC={scores['accuracy']:.4f} F1={scores['macro_f1']:.4f} BACC={scores['balanced_accuracy']:.4f}", flush=True)
    results = pd.DataFrame(result_rows)
    results.to_csv(output / "metrics.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(output / "predictions.csv", index=False)
    pd.DataFrame(cm_rows).to_csv(output / "confusion_matrices.csv", index=False)
    save_json(output / "per_class_metrics.json", reports)
    comparison_rows = []
    for candidate in ("early_lr", "early_xgb", "late_equal", "late_weighted"):
        reference = test_probs["mRNA_lr"].argmax(axis=1)
        pred = test_probs[candidate].argmax(axis=1)
        differences = [metric(y_test[ix], pred[ix])["macro_f1"] - metric(y_test[ix], reference[ix])["macro_f1"] for ix in boot]
        better = int(((pred == y_test) & (reference != y_test)).sum())
        worse = int(((pred != y_test) & (reference == y_test)).sum())
        comparison_rows.append({"candidate": candidate, "reference": "mRNA_lr", "macro_f1_difference": metric(y_test, pred)["macro_f1"] - metric(y_test, reference)["macro_f1"],
                                "paired_ci_low": float(np.quantile(differences, .025)), "paired_ci_high": float(np.quantile(differences, .975)),
                                "accuracy_discordant_better": better, "accuracy_discordant_worse": worse,
                                "mcnemar_exact_p_unadjusted": binomtest(better, better + worse, .5).pvalue if better + worse else 1.})
    from .utils import bh_adjust
    comparison_frame = pd.DataFrame(comparison_rows)
    comparison_frame["mcnemar_fdr_bh"] = bh_adjust(comparison_frame.mcnemar_exact_p_unadjusted)
    comparison_frame.to_csv(output / "paired_comparisons.csv", index=False)
    if cv:
        cv_rows = []
        folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=2028)
        for fold, (inner_train, inner_val) in enumerate(folds.split(train, y[train]), 1):
            cv_prob = {}
            for name in [f"{v}_lr" for v in VIEWS] + ["early_lr"]:
                x, sizes = matrix(specs[name])
                model = fit_model(make_model(sizes, specs[name]["views"], "lr", selected[name]), x[train[inner_train]], y[train[inner_train]], "lr")
                cv_prob[name] = model.predict_proba(x[train[inner_val]])
                cv_rows.append({"fold": fold, "model": name, **metric(y[train[inner_val]], cv_prob[name].argmax(axis=1))})
            p = fused_probability([cv_prob[f"{v}_lr"] for v in VIEWS])
            cv_rows.append({"fold": fold, "model": "late_equal", **metric(y[train[inner_val]], p.argmax(axis=1))})
        pd.DataFrame(cv_rows).to_csv(output / "training_cv.csv", index=False)
    from .interpretation import interpret
    biology = interpret(ROOT, output, models["early_lr"], m, names, y, train, val)
    from .plots import create_figures
    create_figures(output, results, reports, champion, m, names, y, splits, models["early_lr"], biology)
    save_json(output / "run_metadata.json", {"python": platform.python_version(), "platform": platform.platform(),
              "packages": subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True).splitlines(),
              "runtime_seconds": time.perf_counter() - start_time, "completed_utc": datetime.now(timezone.utc).isoformat(),
              "bootstrap": "Stratified paired percentile 95% CI, conditional on fitted models and this cohort. Excludes training, split and upstream normalization uncertainty.",
              "source_sha256": {str(p.relative_to(ROOT)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT / "src/brca_fusion").glob("*.py"))}})
    from .report import write_report
    from .label_audit import label_audit
    label_audit(prepared, output)
    write_report(output)
    save_json(output / "completion.json", {"status": "complete", "validation_champion": champion,
              "runtime_seconds": time.perf_counter() - start_time, "test_n": len(test)})
    print(f"COMPLETE {output}: {time.perf_counter() - start_time:.1f}s", flush=True)
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared", default=str(ROOT / "data/processed/tcga_brca_v1"))
    parser.add_argument("--output", default=str(ROOT / "results/runs" / datetime.now().strftime("%Y%m%d_%H%M%S")))
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--skip-cv", action="store_true")
    args = parser.parse_args()
    if args.bootstrap < 100:
        parser.error("At least 100 bootstrap repetitions required")
    warnings.filterwarnings("error", category=ConvergenceWarning)
    with threadpool_limits(limits=4):
        run(args.prepared, args.output, args.bootstrap, not args.skip_cv)


if __name__ == "__main__":
    main()
