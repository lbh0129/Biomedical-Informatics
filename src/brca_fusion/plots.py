"""Course-ready figures with consistent colors and PNG/SVG exports."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from .data import LABELS, VIEWS

COLORS = {"IDC": "#457c9e", "ILC": "#d18c60", "mRNA": "#438e98", "RPPA": "#9377b6", "mutation": "#c39455"}


def create_figures(output, results, reports, champion, m, names, y, splits, model, biology):
    output = Path(output)
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook", font="DejaVu Sans")
    plt.rcParams.update({"figure.dpi": 140, "savefig.dpi": 220, "axes.spines.top": False,
                        "axes.spines.right": False, "axes.titleweight": "bold", "svg.fonttype": "none"})

    def save(fig, name):
        fig.savefig(figures / (name + ".png"), bbox_inches="tight", facecolor="white")
        fig.savefig(figures / (name + ".svg"), bbox_inches="tight", facecolor="white")
        svg = figures / (name + ".svg")
        svg.write_text("\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines()) + "\n", encoding="utf-8")
        plt.close(fig)

    counts = np.array([np.bincount(y[idx], minlength=2) for idx in splits.values()])
    fig, ax = plt.subplots(figsize=(8.4, 4.5))
    bottom = np.zeros(3)
    for c, label in enumerate(LABELS):
        ax.bar([f"{part.title()} (n={len(idx)})" for part, idx in splits.items()], counts[:, c], bottom=bottom,
               label=label, color=COLORS[label], width=.6)
        for i in range(3):
            ax.text(i, bottom[i] + counts[i, c]/2, str(counts[i, c]), va="center", ha="center", color="white", fontweight="bold")
        bottom += counts[:, c]
    ax.set(title="Matched TCGA-BRCA cohort | one primary tumor per patient", ylabel="Patients")
    ax.legend(frameon=False)
    save(fig, "01_cohort")

    frame = results[results.role == "primary"].sort_values("validation_macro_f1", ascending=True)
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 5.8), sharey=True)
    for ax, key, title in zip(axes, ("accuracy", "macro_f1", "balanced_accuracy"), ("Accuracy", "Macro-F1", "Balanced accuracy")):
        error = np.maximum(np.vstack([frame[key]-frame[key+"_ci_low"], frame[key+"_ci_high"]-frame[key]]), 0)
        ax.barh(frame.model, frame[key], xerr=error, height=.65, color=["#287b86" if n == champion else "#879bb5" for n in frame.model],
                error_kw={"elinewidth": 1, "capsize": 2})
        ax.set(xlim=(0, 1.04), title=title, xlabel="Test score with 95% bootstrap interval")
        ax.grid(axis="y", visible=False)
    fig.suptitle("Multi-omics benchmark | ordered by validation; highlight = validation choice", fontsize=14, fontweight="bold")
    fig.tight_layout()
    save(fig, "02_benchmark")

    cm = pd.read_csv(output / "confusion_matrices.csv")
    candidates = list(dict.fromkeys([champion, "mRNA_lr", "early_lr", "late_equal", "RPPA_lr", "mutation_lr"]))[:4]
    fig, axes = plt.subplots(1, 4, figsize=(13.6, 3.8))
    for ax, name in zip(axes, candidates):
        counts = cm[cm.model == name].pivot(index="true_class", columns="predicted_class", values="count").reindex(index=LABELS, columns=LABELS).to_numpy()
        normal = counts / counts.sum(axis=1, keepdims=True)
        annotations = np.array([[f"{counts[i,j]}\n{normal[i,j]:.1%}" for j in range(2)] for i in range(2)])
        sns.heatmap(normal, annot=annotations, fmt="", cmap="Blues", vmin=0, vmax=1, cbar=False,
                    xticklabels=LABELS, yticklabels=LABELS, linewidths=1, square=True, ax=ax)
        ax.set(title=name, xlabel="Predicted", ylabel="True")
    fig.suptitle("Confusion matrices | counts and within-class recall", fontweight="bold")
    fig.tight_layout()
    save(fig, "03_confusion")

    selected = ["early_lr", "early_without_mRNA", "early_without_RPPA", "early_without_mutation", "early_no_CDH1",
                "late_equal", "late_mRNA_RPPA", "late_mRNA_mutation", "late_RPPA_mutation", "shuffled_labels", "majority"]
    frame = results.set_index("model").loc[selected]
    fig, ax = plt.subplots(figsize=(10.2, 5.8))
    ax.barh(frame.index[::-1], frame.macro_f1.to_numpy()[::-1], color="#438e98")
    for i, value in enumerate(frame.macro_f1.to_numpy()[::-1]):
        ax.text(value+.012, i, f"{value:.3f}", va="center", fontsize=9)
    ax.set(title="Prespecified modality and CDH1 ablations", xlabel="Test Macro-F1", xlim=(0, 1.07))
    ax.grid(axis="y", visible=False)
    save(fig, "04_ablation")

    transformed = model.named_steps["preprocess"].transform(np.hstack([m[v] for v in VIEWS]))
    pca = PCA(n_components=2, svd_solver="full").fit(transformed[splits["train"]])
    projected = pca.transform(transformed[splits["validation"]])
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for c, label in enumerate(LABELS):
        points = projected[y[splits["validation"]] == c]
        ax.scatter(points[:,0], points[:,1], label=label, color=COLORS[label], s=48, alpha=.8, edgecolors="white", linewidth=.5)
    ax.set(title="Validation projection | PCA fitted on train only", xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.1%})", ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
    ax.legend(frameon=False)
    save(fig, "05_pca")

    ranking = biology["ranking"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.7))
    for ax, view in zip(axes, VIEWS):
        frame = ranking[ranking.view == view].head(12).iloc[::-1]
        labels = [n.split("|", 1)[1] if view == "RPPA" else n.split("|")[0] for n in frame.feature]
        ax.barh(labels, frame.importance_abs_standardized_coefficient, color=COLORS[view])
        ax.set(title=view, xlabel="|Standardized LR coefficient|")
        ax.grid(axis="y", visible=False)
    fig.suptitle("Early-fusion LR associations | training data only", fontweight="bold")
    fig.tight_layout()
    save(fig, "06_features")

    top = ranking[ranking.view == "mRNA"].head(15)
    lookup = {raw: j for j, raw in enumerate(model.named_steps["preprocess"].selected_indices_)}
    z = transformed[splits["train"]]
    means = np.array([z[y[splits["train"]] == c][:, [lookup[i] for i in top.raw_column_0based]].mean(axis=0) for c in range(2)]).T
    fig, ax = plt.subplots(figsize=(6.8, 6.8))
    sns.heatmap(means, center=0, cmap="vlag", xticklabels=LABELS, yticklabels=[n.split("|")[0] for n in top.feature],
                ax=ax, cbar_kws={"label": "Mean training-standardized expression"})
    ax.set(title="Top mRNA features | observed training-cohort associations")
    save(fig, "07_expression_heatmap")

    enriched = biology["enrichment"]
    fig, axes = plt.subplots(1, 3, figsize=(20, 5.8))
    for ax, view in zip(axes, VIEWS):
        frame = enriched[(enriched.view == view) & (enriched.overlap_n > 0)].head(7).iloc[::-1]
        terms = [n.split(" R-HSA")[0] for n in frame.pathway]
        ax.barh(np.arange(len(frame)), -np.log10(frame.fdr_bh.clip(lower=1e-300)), color=[COLORS[view] if q < .05 else "#adb6c4" for q in frame.fdr_bh])
        ax.set_yticks(np.arange(len(frame)), [t if len(t) <= 39 else t[:36]+"..." for t in terms])
        ax.axvline(-np.log10(.05), color="#bc6c61", linestyle="--", linewidth=1)
        title = view if (frame.fdr_bh < .05).any() else view + " | no FDR < 0.05"
        ax.set(title=title, xlabel="-log10(BH adjusted p)")
        ax.grid(axis="y", visible=False)
    fig.suptitle("Reactome ORA | each modality uses its measured/detectable background", fontweight="bold")
    fig.tight_layout()
    save(fig, "08_pathways")

    cv_path = output / "training_cv.csv"
    if cv_path.exists():
        cv = pd.read_csv(cv_path)
        fig, ax = plt.subplots(figsize=(8.6, 4.7))
        sns.stripplot(data=cv, x="model", y="macro_f1", color="#438e98", size=8, jitter=.12, ax=ax)
        summary = cv.groupby("model").macro_f1.agg(["mean", "std"])
        for i, name in enumerate(cv.model.unique()):
            ax.errorbar(i, summary.loc[name,"mean"], yerr=summary.loc[name,"std"], fmt="_", markersize=24, capsize=7, color="#263c55")
        ax.set(title="Training-only 3-fold sensitivity | fixed selected parameters", ylabel="Macro-F1", xlabel="", ylim=(0, 1))
        save(fig, "09_training_cv")

    fig, ax = plt.subplots(figsize=(8.3, 4.6))
    fractions = [np.isnan(m[v][splits["train"]]).mean() for v in VIEWS]
    ax.bar(VIEWS, np.array(fractions)*100, color=[COLORS[v] for v in VIEWS], width=.55)
    for i, f in enumerate(fractions):
        ax.text(i, f*100+.05, f"{f:.2%}", ha="center")
    ax.set(title="Missing assay values | training subset", ylabel="Missing cells (%)", ylim=(0, max(fractions)*120+.4))
    save(fig, "10_missingness")
