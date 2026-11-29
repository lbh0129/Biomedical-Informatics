"""Inductive training-only adapters and patient nested partitions."""
from pathlib import Path
import hashlib
import json
import numpy as np
from sklearn.model_selection import StratifiedKFold
from brca_fusion.data import ROOT, VIEWS, load_data, patient_split


def development_data():
    matrices, y, names, cohort = load_data(ROOT / "data/processed/tcga_brca_v1")
    old = patient_split(y)
    dev = np.sort(np.r_[old["train"], old["validation"]])
    if len(dev) != 628 or set(dev) & set(old["test"]):
        raise ValueError("Historical holdout leaked into development")
    # Do not return historical evaluation features/labels to the experiment runner.
    return {v: matrices[v][dev] for v in VIEWS}, y[dev], names, cohort.iloc[dev].reset_index(drop=True), dev


def nested_splits(y, cohort, config):
    outer = StratifiedKFold(config["outer_folds"], shuffle=True, random_state=config["split_seed"])
    output = []
    for fold, (train, test) in enumerate(outer.split(np.zeros(len(y)), y)):
        inner_cv = StratifiedKFold(config["inner_folds"], shuffle=True, random_state=config["split_seed"] + fold + 1)
        inner = [(train[a], train[b]) for a, b in inner_cv.split(train, y[train])]
        for a, b in [(train, test)] + inner:
            if set(cohort.iloc[a].PATIENT_ID) & set(cohort.iloc[b].PATIENT_ID):
                raise ValueError("Patient overlap in nested split")
        output.append({"outer_train": train, "outer_test": test, "inner": inner})
    return output


class DeepPreprocessor:
    """No label-driven selection: variance RNA, prevalence mutation, assay RPPA.

    Natural observation masks are separate from zero values. Standardize continuous
    values only. Mutations remain raw binary and observed for confirmed WXS rows.
    """
    def __init__(self, config, exclude_cdh1=False):
        self.config = config
        self.exclude_cdh1 = exclude_cdh1

    def fit(self, matrices, names, indices):
        self.fit_indices_ = np.asarray(indices).copy()
        self.indices_, self.mean_, self.scale_, self.median_, self.names_ = {}, {}, {}, {}, {}
        for view in VIEWS:
            x = matrices[view][indices].astype(float)
            if np.isinf(x).any():
                raise ValueError("Infinite input measurement")
            keep = np.isnan(x).mean(axis=0) <= .20
            if self.exclude_cdh1:
                keep &= np.array(["CDH1" not in f.split("|")[0].split() for f in names[view]])
            if view == "mutation":
                count = np.nansum(x, axis=0)
                if not np.isin(x[np.isfinite(x)], [0, 1]).all():
                    raise ValueError("Mutation values must be binary calls")
                keep &= (count >= 3) & ((x == 0).sum(axis=0) >= 3)
                rank = count
                limit = self.config["mutation_features"]
            else:
                rank = np.zeros(x.shape[1])
                rank[keep] = np.nanvar(x[:, keep], axis=0)
                keep &= rank > 1e-12
                limit = self.config["rna_features"] if view == "mRNA" else x.shape[1]
            eligible = np.flatnonzero(keep)
            selected = eligible[np.argsort(-rank[eligible], kind="stable")[:limit]]
            selected = np.sort(selected)
            if not len(selected):
                raise ValueError(f"No train features for {view}")
            values = x[:, selected]
            median = np.nanmedian(values, axis=0)
            clean = np.where(np.isfinite(values), values, median)
            self.indices_[view] = selected
            self.median_[view] = median
            self.names_[view] = names[view][selected]
            self.mean_[view] = np.zeros(len(selected)) if view == "mutation" else clean.mean(axis=0)
            self.scale_[view] = np.ones(len(selected)) if view == "mutation" else np.maximum(clean.std(axis=0), 1e-6)
        return self

    def transform(self, matrices, indices):
        values, observed = {}, {}
        for view in VIEWS:
            raw = matrices[view][np.asarray(indices)][:, self.indices_[view]].astype(float)
            mask = np.isfinite(raw)
            clean = np.where(mask, raw, self.median_[view])
            z = (clean - self.mean_[view]) / self.scale_[view]
            z[~mask] = 0
            values[view], observed[view] = z.astype(np.float32), mask.astype(np.float32)
        return values, observed


def read_pathways():
    path = ROOT / "data/reference/Reactome_2022.gmt"
    expected = json.loads(path.with_suffix(".metadata.json").read_text())["sha256"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("Reactome changed")
    result = {}
    for line in path.read_text().splitlines():
        cells = line.split("\t")
        genes = {g for g in cells[2:] if g}
        if 5 <= len(genes) <= 500:
            result[cells[0]] = genes
    return result


def pathway_maps(names, pathway_count=48):
    library = read_pathways()
    targets = {v: [set(f.split("|")[0].split()) for f in names[v]] for v in VIEWS}
    candidates = []
    for term, genes in library.items():
        coverage = {v: sum(bool(t & genes) for t in targets[v]) for v in VIEWS}
        if coverage["mRNA"] >= 3 and sum(coverage.values()) >= 5:
            score = sum(coverage[v] / len(targets[v]) for v in VIEWS)
            candidates.append((score, term))
    terms = [term for _, term in sorted(candidates, key=lambda row: (-row[0], row[1]))[:pathway_count]]
    if len(terms) != pathway_count:
        raise ValueError("Insufficient covered fixed pathways")
    maps, audit = {}, {}
    for view in VIEWS:
        matrix = np.zeros((len(targets[view]), pathway_count + 1), dtype=np.float32)
        for j, term in enumerate(terms):
            for i, genes in enumerate(targets[view]):
                overlap = genes & library[term]
                if overlap:
                    # RPPA multitarget assay contributes fractional membership; it
                    # remains ONE original antibody/measurement feature, not cloned.
                    matrix[i, j] = len(overlap) / len(genes)
        uncovered = matrix[:, :-1].sum(axis=1) == 0
        matrix[uncovered, -1] = 1
        maps[view] = matrix
        audit[view] = {"features": len(matrix), "covered_by_selected_pathways": int((~uncovered).sum()),
                       "unmapped_private_token": int(uncovered.sum()), "edges": int((matrix > 0).sum())}
    return maps, terms + ["UNMAPPED_PRIVATE"], audit


def randomize_map(matrix, seed):
    """Weighted bipartite edge swaps retain each named feature/pathway degree.

    Preserve structural degrees exactly. Move original edge weight along its
    feature so each assay's fractional membership multiset is also retained.
    UNMAPPED_PRIVATE connections are retained and are not called Reactome edges.
    """
    rng = np.random.default_rng(seed)
    output = matrix.copy()
    edges = [tuple(e) for e in np.argwhere(output[:, :-1] > 0)]
    edge_set = set(edges)
    accepted = 0
    for _ in range(max(1, len(edges) * 20)):
        if len(edges) < 2:
            break
        a, b = rng.choice(len(edges), 2, replace=False)
        f1, p1 = edges[a]
        f2, p2 = edges[b]
        if f1 == f2 or p1 == p2 or (f1, p2) in edge_set or (f2, p1) in edge_set:
            continue
        w1, w2 = output[f1, p1], output[f2, p2]
        output[f1, p1] = output[f2, p2] = 0
        output[f1, p2], output[f2, p1] = w1, w2
        edge_set.remove((f1, p1)); edge_set.remove((f2, p2))
        edge_set.add((f1, p2)); edge_set.add((f2, p1))
        edges[a], edges[b] = (f1, p2), (f2, p1)
        accepted += 1
    np.testing.assert_array_equal((matrix > 0).sum(axis=0), (output > 0).sum(axis=0))
    np.testing.assert_array_equal((matrix > 0).sum(axis=1), (output > 0).sum(axis=1))
    return output, {"accepted_swaps": accepted, "edge_retention_fraction": len(set(map(tuple, np.argwhere(matrix[:, :-1] > 0))) & edge_set) / max(1, len(edges)),
                    "row_and_column_degree_equal": True, "seed": seed}
