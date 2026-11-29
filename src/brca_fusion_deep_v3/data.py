"""Training-scoped feature selection and fixed, audited Reactome structure."""
import hashlib
import json
import warnings
import numpy as np
from scipy import sparse
from sklearn.feature_selection import f_classif
from brca_fusion.data import ROOT, VIEWS
from brca_fusion_deep.data import development_data, nested_splits
from brca_fusion_deep.data import randomize_map as _legacy_randomize


class Preprocessor:
    """Selection, imputation and scale are estimated exclusively on fit_indices_."""
    def __init__(self, config):
        self.config = dict(config)

    def fit(self, matrices, names, indices, y=None):
        self.fit_indices_ = np.asarray(indices, dtype=int).copy()
        self.indices_, self.mean_, self.scale_, self.median_, self.names_ = {}, {}, {}, {}, {}
        scheme = self.config.get("input_scheme", "variance2048")
        if scheme not in {"old_variance512", "variance2048", "supervised1024"}:
            raise ValueError(f"Unknown input scheme: {scheme}")
        self.supervised_selection_ = scheme == "supervised1024"
        if self.supervised_selection_ and y is None:
            raise ValueError("Supervised feature selection needs training labels")
        for view in VIEWS:
            x = np.asarray(matrices[view][self.fit_indices_], dtype=float)
            if np.isinf(x).any():
                raise ValueError("Infinite input measurement")
            keep = np.isnan(x).mean(axis=0) <= .20
            rank = np.zeros(x.shape[1])
            if view == "mutation":
                if not np.isin(x[np.isfinite(x)], [0, 1]).all():
                    raise ValueError("Mutation must retain binary public-call encoding")
                rank = np.nansum(x, axis=0)
                keep &= (rank >= 3) & ((x == 0).sum(axis=0) >= 3)
                limit = self.config.get("mutation_features", 256)
            else:
                rank[keep] = np.nanvar(x[:, keep], axis=0)
                keep &= rank > 1e-12
                limit = {"old_variance512": 512, "variance2048": 2048, "supervised1024": 1024}[scheme] if view == "mRNA" else x.shape[1]
                if view == "mRNA" and self.supervised_selection_:
                    eligible = np.flatnonzero(keep)
                    z = x[:, eligible]
                    z = np.where(np.isfinite(z), z, np.nanmedian(z, axis=0))
                    labels = np.asarray(y)[self.fit_indices_]
                    if len(np.unique(labels)) != 2:
                        raise ValueError("Training labels must contain both classes")
                    with warnings.catch_warnings():
                        warnings.simplefilter("error", RuntimeWarning)
                        scores, _ = f_classif(z, labels)
                    rank[eligible] = np.nan_to_num(scores, nan=0., posinf=np.finfo(float).max)
            eligible = np.flatnonzero(keep)
            selected = np.sort(eligible[np.argsort(-rank[eligible], kind="stable")[:limit]])
            if not len(selected):
                raise ValueError(f"No eligible training features in {view}")
            raw = x[:, selected]
            median = np.nanmedian(raw, axis=0)
            clean = np.where(np.isfinite(raw), raw, median)
            self.indices_[view], self.names_[view] = selected, np.asarray(names[view])[selected]
            self.median_[view] = median
            self.mean_[view] = np.zeros(len(selected)) if view == "mutation" else clean.mean(axis=0)
            self.scale_[view] = np.ones(len(selected)) if view == "mutation" else np.maximum(clean.std(axis=0), 1e-6)
        return self

    def transform(self, matrices, indices):
        values, observed = {}, {}
        for view in VIEWS:
            raw = np.asarray(matrices[view][np.asarray(indices)][:, self.indices_[view]], dtype=float)
            if np.isinf(raw).any():
                raise ValueError("Infinite input measurement")
            mask = np.isfinite(raw)
            clean = np.where(mask, raw, self.median_[view])
            z = (clean - self.mean_[view]) / self.scale_[view]
            z[~mask] = 0
            values[view], observed[view] = z.astype(np.float32), mask.astype(np.float32)
        return values, observed


DeepPreprocessor = Preprocessor


def read_pathways():
    """Full immutable library: retain large terms for ANY-annotation audit."""
    path = ROOT / "data/reference/Reactome_2022.gmt"
    expected = json.loads(path.with_suffix(".metadata.json").read_text())["sha256"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("Reactome content hash mismatch")
    result = {}
    for line in path.read_text().splitlines():
        cells = line.split("\t")
        result[cells[0]] = {g for g in cells[2:] if g}
    return result


def _overlap_audit(binary):
    x = binary.astype(np.int32)
    intersections = x.T @ x
    degree = x.sum(axis=0)
    union = degree[:, None] + degree[None, :] - intersections
    upper = np.triu(np.ones(union.shape, dtype=bool), 1) & (union > 0)
    jaccard = np.divide(intersections, union, out=np.zeros_like(union, dtype=float), where=union > 0)
    duplicates = upper & (intersections == degree[:, None]) & (intersections == degree[None, :]) & (degree[:, None] > 0)
    return {"nonempty_pathways": int((degree > 0).sum()), "duplicate_nonempty_projected_pairs": int(duplicates.sum()),
            "mean_pairwise_jaccard": float(jaccard[upper].mean()) if upper.any() else 0.,
            "max_pairwise_jaccard": float(jaccard[upper].max()) if upper.any() else 0.,
            "feature_degree_mean": float(binary.sum(axis=1).mean()), "feature_degree_max": int(binary.sum(axis=1).max(initial=0))}


def pathway_maps(names, pathway_count=128, selection="greedy"):
    """Label-free coverage gain with overlap penalty, using exact GMT symbols.

    No hierarchy DAG is available in this GMT. Smaller term size breaks ties as
    an explicit specificity heuristic; it is not an inferred Reactome hierarchy.
    """
    library = read_pathways()
    targets = {v: [set(str(f).split("|")[0].split()) for f in names[v]] for v in VIEWS}
    eligible_library = {term: genes for term, genes in library.items() if 5 <= len(genes) <= 500}
    terms_all, projections = [], []
    for term in sorted(eligible_library):
        genes = eligible_library[term]
        row = np.array([bool(t & genes) for v in VIEWS for t in targets[v]], dtype=bool)
        rna_count = row[:len(targets["mRNA"])].sum()
        if (rna_count >= 3 and row.sum() >= 5) if selection == "legacy" else row.sum() >= 3:
            terms_all.append(term)
            projections.append(row)
    if not projections:
        raise ValueError("No eligible Reactome terms overlap selected features")
    binary = np.asarray(projections)
    weights = np.concatenate([np.full(len(targets[v]), 1 / len(targets[v])) for v in VIEWS])
    if selection == "legacy":
        boundaries = np.cumsum([0] + [len(targets[v]) for v in VIEWS])
        # Same scalar operation order as v2 avoids reordering exact coverage ties.
        scores = [sum(int(row[boundaries[k]:boundaries[k + 1]].sum()) / len(targets[v])
                      for k, v in enumerate(VIEWS)) for row in binary]
        chosen = sorted(range(len(terms_all)), key=lambda j: (-scores[j], terms_all[j]))[:pathway_count]
    elif selection == "greedy":
        # CSR avoids repeatedly scanning the entire high-dimensional dense matrix.
        membership = sparse.csr_matrix(binary.astype(float))
        covered = np.zeros(binary.shape[1], dtype=bool)
        max_overlap = np.zeros(len(binary))
        sizes = binary.sum(axis=1)
        selected_signature = set()
        chosen = []
        for _ in range(min(pathway_count, len(binary))):
            novelty = np.asarray(membership @ (weights * ~covered)).ravel()
            total = np.asarray(membership @ weights).ravel()
            # Novel coverage dominates; residual term utility allows overlapping
            # biological resolution once all available features have been covered.
            scores = (novelty + .02 * total) * (1 - .80 * max_overlap)
            scores[chosen] = -np.inf
            for j, row in enumerate(binary):
                if row.tobytes() in selected_signature:
                    scores[j] = -np.inf
            if not np.isfinite(scores).any():
                break
            best = min(np.flatnonzero(scores == np.max(scores)), key=lambda j: (len(eligible_library[terms_all[j]]), terms_all[j]))
            chosen.append(int(best))
            selected_signature.add(binary[best].tobytes())
            covered |= binary[best]
            intersect = np.asarray(membership @ binary[best].astype(float)).ravel()
            union = sizes + sizes[best] - intersect
            max_overlap = np.maximum(max_overlap, intersect / np.maximum(union, 1))
    else:
        raise ValueError("selection must be greedy or legacy")
    terms = [terms_all[j] for j in chosen]
    all_genes = set().union(*library.values())
    candidate_genes = set().union(*eligible_library.values())
    maps, audit = {}, {}
    for view in VIEWS:
        matrix = np.zeros((len(targets[view]), len(terms)), dtype=np.float32)
        for i, genes in enumerate(targets[view]):
            for j, term in enumerate(terms):
                if genes:
                    matrix[i, j] = len(genes & library[term]) / len(genes)
        any_annotation = np.array([bool(t & all_genes) for t in targets[view]])
        candidate_annotation = np.array([bool(t & candidate_genes) for t in targets[view]])
        selected = matrix.sum(axis=1) > 0
        maps[view] = matrix
        audit[view] = {"features": len(matrix), "any_reactome_annotation": int(any_annotation.sum()),
            "any_annotation_fraction": float(any_annotation.mean()), "covered_by_selected_pathways": int(selected.sum()),
            "selected_coverage_fraction": float(selected.mean()), "no_exact_symbol_annotation": int((~any_annotation).sum()),
            "annotated_excluded_by_size_rule": int((any_annotation & ~candidate_annotation).sum()),
            "annotated_uncovered_by_budget_or_projected_rule": int((candidate_annotation & ~selected).sum()),
            "unannotated_features": [str(f) for f, yes in zip(names[view], any_annotation) if not yes],
            "annotated_but_unselected_features": [str(f) for f, yes, cov in zip(names[view], any_annotation, selected) if yes and not cov],
            "symbol_mapping": "Exact symbols before | only; Entrez suffix retained in feature ID but not resolved; no alias or obsolete-ID rescue; unannotated may include unresolved old symbols.",
            "edges": int((matrix > 0).sum()), **_overlap_audit(matrix > 0)}
    audit["selection"] = {"rule": selection, "requested_pathways": pathway_count, "selected_pathways": len(terms),
        "full_library_terms": len(library), "size_eligible_terms": len(eligible_library), "projected_candidates": len(terms_all),
        "hierarchy": "No DAG used; smaller full-library term breaks score ties only", "combined_projection": _overlap_audit(np.concatenate([maps[v] > 0 for v in VIEWS]))}
    return maps, terms, audit


def randomize_map(matrix, seed):
    """Keep each feature/pathway degree and per-assay membership-weight multiset."""
    augmented = np.column_stack([matrix, np.zeros(len(matrix), dtype=matrix.dtype)])
    randomized, audit = _legacy_randomize(augmented, seed)
    return randomized[:, :-1], audit
