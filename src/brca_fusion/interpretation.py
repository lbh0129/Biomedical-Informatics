"""Real gene/antibody mapping and exploratory Reactome enrichment."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from .data import VIEWS
from .utils import ora, checked_write, fetch


def interpret(root, output, model, m, names, y, train, val):
    from .experiment import metric, save_json
    output = Path(output)
    pre = model.named_steps["preprocess"]
    indices = pre.selected_indices_
    coef = model.named_steps["classifier"].coef_[0]
    features = np.concatenate([names[v] for v in VIEWS])
    views = np.concatenate([[v] * len(names[v]) for v in VIEWS])
    records, mappings = [], []
    for view in VIEWS:
        for feature in names[view]:
            if view == "RPPA":
                targets, assay = feature.split("|", 1)
                mappings.append({"view": view, "feature": feature, "gene_symbols": ";".join(targets.split()), "entrez_id": "", "assay": assay,
                                 "mapping_source": "DataHub Composite.Element.REF; multiple targets preserved; phosphorylation sites remain assay-specific"})
            else:
                symbol, identifier = feature.split("|")
                mappings.append({"view": view, "feature": feature, "gene_symbols": symbol, "entrez_id": identifier, "assay": "",
                                 "mapping_source": "DataHub Hugo_Symbol and Entrez_Gene_Id; historical symbols retained for reproducibility"})
    mapping = pd.DataFrame(mappings)
    mapping.to_csv(output / "feature_mapping.csv", index=False)
    for j, idx in enumerate(indices):
        records.append({"feature": features[idx], "view": views[idx], "raw_column_0based": int(idx),
                        "gene_symbols": ";".join(features[idx].split("|")[0].split()),
                        "importance_abs_standardized_coefficient": float(abs(coef[j])),
                        "coefficient_ILC_vs_IDC": float(coef[j])})
    ranking = pd.DataFrame(records).sort_values("importance_abs_standardized_coefficient", ascending=False)
    ranking.to_csv(output / "feature_importance.csv", index=False)
    # Descriptive marker evidence comes from training patients only, not a new
    # feature-discovery step. Retain actual measurement units and sample counts.
    marker_rows = []
    for view in VIEWS:
        for j, feature in enumerate(names[view]):
            if "CDH1" not in feature.split("|")[0].split() and not (view == "RPPA" and "CTNNB1" in feature.split("|")[0].split()):
                continue
            for c, label in enumerate(["IDC", "ILC"]):
                values = m[view][train[y[train] == c], j]
                values = values[np.isfinite(values)]
                marker_rows.append({"view": view, "feature": feature, "histology": label, "n_nonmissing": len(values),
                                    "mean": float(values.mean()), "median": float(np.median(values)),
                                    "fraction_mutated": float(values.mean()) if view == "mutation" else "",
                                    "unit": "0/1 nonsynonymous call" if view == "mutation" else "log2(RSEM+1)" if view == "mRNA" else "supplied log2 RPPA abundance"})
    pd.DataFrame(marker_rows).to_csv(output / "marker_associations.csv", index=False)
    # Validation permutation of predeclared coefficient-ranked features; not the test set.
    x = np.hstack([m[v] for v in VIEWS])
    x_val = x[val]
    base = metric(y[val], model.predict(x_val))["macro_f1"]
    rng = np.random.default_rng(2030)
    permutation = []
    for row in ranking.head(30).itertuples():
        differences = []
        for _ in range(5):
            shuffled = x_val.copy()
            shuffled[:, row.raw_column_0based] = rng.permutation(shuffled[:, row.raw_column_0based])
            differences.append(base - metric(y[val], model.predict(shuffled))["macro_f1"])
        permutation.append({"view": row.view, "feature": row.feature, "macro_f1_drop_mean": float(np.mean(differences)),
                            "macro_f1_drop_std": float(np.std(differences, ddof=1)), "repeats": 5})
    pd.DataFrame(permutation).to_csv(output / "validation_permutation_importance.csv", index=False)
    library = Path(root) / "data/reference/Reactome_2022.gmt"
    expected = json.loads(library.with_suffix(".metadata.json").read_text())["sha256"]
    if hashlib.sha256(library.read_bytes()).hexdigest() != expected:
        raise ValueError("Reactome snapshot checksum mismatch")
    pathways = {cells[0]: {g for g in cells[2:] if g} for cells in [line.split("\t") for line in library.read_text().splitlines()]}
    covered = set().union(*pathways.values())
    enrichment_frames, ora_metadata = [], {}
    # Mutation ORA conditions on genes varying and sufficiently prevalent in train,
    # because an observed WXS variant schema is not an exon coverage annotation.
    for view, top_n in [("mRNA", 50), ("RPPA", 20), ("mutation", 30)]:
        top = ranking[ranking.view == view].head(top_n)
        top.to_csv(output / f"top_{view}.csv", index=False)
        all_symbols = {g for feature in names[view] for g in feature.split("|")[0].split()}
        if view == "mutation":
            counts = m[view][train].sum(axis=0)
            eligible = (counts >= 3) & (len(train) - counts >= 3)
            all_symbols = {feature.split("|")[0] for feature in names[view][eligible]}
        background = all_symbols & covered
        query = {g for feature in top.feature for g in feature.split("|")[0].split()} & background
        enriched = ora(query, background, pathways)
        enriched.insert(0, "view", view)
        enrichment_frames.append(enriched)
        ora_metadata[view] = {"top_feature_n": len(top), "query_mapped_n": len(query), "background_mapped_n": len(background),
                              "tested_pathways": len(enriched), "fdr05_pathways": int((enriched.fdr_bh < .05).sum())}
    enrichment = pd.concat(enrichment_frames, ignore_index=True)
    enrichment.to_csv(output / "reactome_enrichment_all.csv", index=False)
    enrichment[enrichment.fdr_bh < .05].to_csv(output / "reactome_enrichment_fdr05.csv", index=False)
    # Verify a small set of gene names externally; no patient data leave the computer.
    important = ranking[ranking.view != "RPPA"].groupby("view", sort=False).head(30)
    identifiers = sorted({feature.split("|")[1] for feature in important.feature})
    cache = Path(root) / "data/reference/top_gene_annotations.json"
    if not cache.exists():
        response = fetch("https://mygene.info/v3/gene", method="POST", data={"ids": ",".join(identifiers), "fields": "symbol,name,entrezgene,taxid", "species": "human"})
        parsed = json.loads(response)
        if not isinstance(parsed, list):
            raise ValueError("MyGene returned an unexpected response")
        checked_write(cache, response)
    annotations = json.loads(cache.read_text())
    metadata = {"interpretation_model": "early_lr, prespecified independently of test rank",
                "ranking": "Absolute standardized binary LR coefficients fitted on training only; positive sign associates with ILC versus IDC; correlation is not causality and correlated features share credit.",
                "gene_mapping": "Explicit upstream Hugo symbols and Entrez IDs; RPPA Composite.Element.REF gives protein targets and antibody/phosphosite assay labels. Ambiguous multitarget assays are not assigned to a single gene.",
                "annotation_service": "MyGene human Entrez lookup of the top 30 selected mRNA and mutation features; frozen gene-name facts; no expression, labels or patient identifiers transmitted.",
                "annotation_sha256": hashlib.sha256(cache.read_bytes()).hexdigest(),
                "reactome": ora_metadata,
                "ora": "One-sided hypergeometric test, pathway/background intersection size 5..500, BH over ALL eligible pathways including zero-overlap sets. Three prespecified modality-specific exploratory families; not a single combined discovery family.",
                "background": "mRNA: all identifier-valid measured genes with Reactome membership. RPPA: all assayed protein targets with membership (targeted-panel enrichment). Mutation: train-prevalent variable genes with membership, conditional on variant detectability.",
                "limitations": "Top-list cutoffs are prespecified but feature selection is supervised and pathways correlated; ORA is hypothesis generation. RPPA is a targeted assay, not whole-proteome coverage. Mutation zero does not guarantee coverage or true wild type.",
                "library_sha256": expected}
    save_json(output / "biological_analysis.json", metadata)
    print(f"BIOLOGY: {ora_metadata}", flush=True)
    return {"ranking": ranking, "enrichment": enrichment, "metadata": metadata, "annotations": annotations}
