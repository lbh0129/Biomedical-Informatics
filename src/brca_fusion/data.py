"""Match TCGA primary tumors by exact sample and patient IDs, never row order."""
from pathlib import Path
import gzip
import hashlib
import json
import re
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

LABELS = ["IDC", "ILC"]
VIEWS = ["mRNA", "RPPA", "mutation"]
NONSYNONYMOUS = {"Missense_Mutation", "Nonsense_Mutation", "Frame_Shift_Del", "Frame_Shift_Ins",
                 "In_Frame_Del", "In_Frame_Ins", "Splice_Site", "Translation_Start_Site", "Nonstop_Mutation"}
ROOT = Path(__file__).resolve().parents[2]


def checked_table(folder, name, **kwargs):
    path = folder / (name + ".gz")
    if not path.exists():
        path = folder / name
    return pd.read_csv(path, sep="\t", comment="#", **kwargs)


def row_hashes(x):
    return [hashlib.sha256(np.ascontiguousarray(row, dtype="<f8").tobytes()).hexdigest() for row in x]


def patient_split(y, seed=2026):
    # Preparation enforces one sample per unique patient; splitting rows is patient splitting.
    development, test = train_test_split(np.arange(len(y)), test_size=.20, stratify=y, random_state=seed)
    train, val = train_test_split(development, test_size=.25, stratify=y[development], random_state=seed + 1)
    return {"train": np.sort(train), "validation": np.sort(val), "test": np.sort(test)}


def prepare(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((ROOT / "data/cbioportal_manifest.json").read_text())
    for entry in manifest["files"]:
        if hashlib.sha256((ROOT / entry["path"]).read_bytes()).hexdigest() != entry["local_sha256"]:
            raise ValueError(f"Raw checksum changed: {entry['path']}")
    folder = ROOT / "data/raw/cbioportal"
    clinical = checked_table(folder, "data_clinical_sample.txt", dtype=str)
    patients = checked_table(folder, "data_clinical_patient.txt", dtype=str)
    if clinical.SAMPLE_ID.duplicated().any() or patients.PATIENT_ID.duplicated().any():
        raise ValueError("Duplicate upstream clinical sample/patient identifiers")
    rppa = checked_table(folder, "data_rppa.txt")
    rna = checked_table(folder, "data_mrna_seq_v2_rsem.txt", low_memory=False)
    panel = checked_table(folder, "data_gene_panel_matrix.txt", dtype=str)
    case_text = (folder / "case_lists_cases_sequenced.txt").read_text()
    sequenced = set(next(line.split(":", 1)[1].strip().split("\t") for line in case_text.splitlines() if line.startswith("case_list_ids:")))
    wxs = set(panel.loc[panel.mutations == "WXS", "SAMPLE_ID"])
    rna_samples = {s for s in rna.columns if s.startswith("TCGA-")}
    rppa_samples = {s for s in rppa.columns if s.startswith("TCGA-")}
    eligible = clinical.ONCOTREE_CODE.isin(LABELS) & clinical.SAMPLE_TYPE.eq("Primary")
    records = clinical[["PATIENT_ID", "SAMPLE_ID", "ONCOTREE_CODE", "TUMOR_TYPE", "SAMPLE_TYPE", "TISSUE_SOURCE_SITE_CODE"]].copy()
    records["eligible_histology_and_primary"] = eligible
    records["has_mRNA"] = records.SAMPLE_ID.isin(rna_samples)
    records["has_RPPA"] = records.SAMPLE_ID.isin(rppa_samples)
    records["has_mutation_profile"] = records.SAMPLE_ID.isin(sequenced & wxs)
    records["has_clinical_patient"] = records.PATIENT_ID.isin(patients.PATIENT_ID)
    records["included"] = records[["eligible_histology_and_primary", "has_mRNA", "has_RPPA", "has_mutation_profile", "has_clinical_patient"]].all(axis=1)
    matched = records[records.included].sort_values(["PATIENT_ID", "SAMPLE_ID"]).copy()
    # If future dataset versions have multiple primary samples, retain the first ID,
    # using no measurements or labels to choose among them; record exclusions.
    duplicate_patients = matched.PATIENT_ID.duplicated(keep="first")
    discarded_sample_ids = set(matched.loc[duplicate_patients, "SAMPLE_ID"])
    records.loc[records.SAMPLE_ID.isin(discarded_sample_ids), "included"] = False
    matched = matched.loc[~duplicate_patients].reset_index(drop=True)
    if not matched.SAMPLE_ID.str.match(r"^TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}-01$").all():
        raise ValueError("Expected TCGA primary-tumor sample barcodes")
    if not (matched.SAMPLE_ID.str[:12] == matched.PATIENT_ID).all():
        raise ValueError("Clinical patient and sample barcodes disagree")
    samples = matched.SAMPLE_ID.tolist()
    rna["Entrez_Gene_Id"] = pd.to_numeric(rna.Entrez_Gene_Id, errors="coerce")
    # Identifier-only exclusion; no supervised filtering before the split.
    valid_rna = rna.Entrez_Gene_Id.notna() & rna.Entrez_Gene_Id.gt(0) & rna.Hugo_Symbol.notna() & rna.Hugo_Symbol.ne("?")
    rna = rna[valid_rna].copy()
    rna["feature"] = rna.Hugo_Symbol.astype(str) + "|" + rna.Entrez_Gene_Id.astype(int).astype(str)
    duplicated_gene_rows = int(rna.feature.duplicated().sum())
    duplicated_gene_ids = sorted(rna.loc[rna.feature.duplicated(keep=False), "feature"].unique().tolist())
    if duplicated_gene_rows:
        # Deterministic identifier-level aggregation, independent of all outcome labels.
        rna = rna.groupby("feature", sort=True)[samples].mean().reset_index()
    rna_values = rna[samples].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float).T
    if np.nanmin(rna_values) < 0:
        raise ValueError("RSEM values should be nonnegative")
    rna_values = np.log2(rna_values + 1)  # Stateless sample-wise transform.
    rppa_names = rppa.iloc[:, 0].astype(str).to_numpy()
    if len(set(rppa_names)) != len(rppa_names):
        raise ValueError("Repeated RPPA assay identifiers")
    rppa_values = rppa[samples].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float).T
    mutations = checked_table(folder, "data_mutations.txt", usecols=["Hugo_Symbol", "Entrez_Gene_Id", "Tumor_Sample_Barcode", "Variant_Classification", "FILTER"], dtype=str)
    nonsyn = mutations[mutations.Variant_Classification.isin(NONSYNONYMOUS)].copy()
    # Public MAF is already called/filtered. Preserve explicit PASS and missing-dot filters.
    nonsyn = nonsyn[nonsyn.FILTER.isin(["PASS", "."]) | nonsyn.FILTER.isna()]
    nonsyn["entrez"] = pd.to_numeric(nonsyn.Entrez_Gene_Id, errors="coerce")
    nonsyn = nonsyn[nonsyn.entrez.gt(0) & nonsyn.Hugo_Symbol.notna() & nonsyn.Hugo_Symbol.ne("?")].copy()
    nonsyn["feature"] = nonsyn.Hugo_Symbol + "|" + nonsyn.entrez.astype(int).astype(str)
    mutation_names = np.array(sorted(nonsyn.feature.unique()))
    sample_index, gene_index = {s: i for i, s in enumerate(samples)}, {g: i for i, g in enumerate(mutation_names)}
    mutation_values = np.zeros((len(samples), len(mutation_names)), dtype=np.uint8)
    pairs = nonsyn[nonsyn.Tumor_Sample_Barcode.isin(samples)][["Tumor_Sample_Barcode", "feature"]].drop_duplicates()
    for sample, gene in pairs.itertuples(index=False, name=None):
        mutation_values[sample_index[sample], gene_index[gene]] = 1
    if not set(samples) <= sequenced & wxs:
        raise ValueError("Zero mutation encoding requires confirmed WXS profiling")
    matrices = {"mRNA": rna_values, "RPPA": rppa_values, "mutation": mutation_values}
    names = {"mRNA": rna.feature.to_numpy(), "RPPA": rppa_names, "mutation": mutation_names}
    for view, x in matrices.items():
        if np.isinf(x).any():
            raise ValueError(f"Infinite values in {view}")
        if np.isnan(x).all(axis=1).any():
            raise ValueError(f"Whole missing assay row in {view}")
    full_profiles = row_hashes(np.hstack([matrices[v] for v in VIEWS]))
    if len(full_profiles) != len(set(full_profiles)):
        raise ValueError("Repeated complete profiles require patient/sample review")
    matched["label"] = matched.ONCOTREE_CODE.map({"IDC": 0, "ILC": 1})
    matched["profile_sha256"] = full_profiles
    matched.to_csv(output / "cohort.csv", index=False)
    records.to_csv(output / "cohort_inclusion_audit.csv", index=False)
    for view in VIEWS:
        pd.DataFrame({"feature": names[view]}).to_csv(output / f"{view}_features.csv", index=False)
    np.savez_compressed(output / "matrices.npz", **matrices, y=matched.label.to_numpy(dtype=int))
    label_count = lambda frame: {str(k): int(v) for k, v in frame.ONCOTREE_CODE.value_counts().items()}
    audit = {"source_study": manifest["study"], "source_commit": manifest["commit"], "clinical_samples": len(clinical),
             "clinical_patients": len(patients), "rna_samples": len(rna_samples), "rppa_samples": len(rppa_samples),
             "sequenced_case_list_samples": len(sequenced), "wxs_panel_samples": len(wxs),
             "clinical_histology_counts": label_count(clinical), "eligible_idc_ilc_primary": int(eligible.sum()),
             "intersection_before_patient_dedup": int(records[["eligible_histology_and_primary", "has_mRNA", "has_RPPA", "has_mutation_profile", "has_clinical_patient"]].all(axis=1).sum()),
             "patient_duplicate_samples_excluded": len(discarded_sample_ids), "cohort_n": len(matched), "unique_patients": matched.PATIENT_ID.nunique(),
             "cohort_class_counts": label_count(matched), "features": {v: len(names[v]) for v in VIEWS},
             "duplicate_expression_gene_rows_aggregated": duplicated_gene_rows,
             "duplicate_expression_gene_ids": duplicated_gene_ids,
             "duplicate_expression_aggregation": "Arithmetic mean of RSEM values for identical symbol|Entrez rows before log2(x+1); no labels used.",
             "missing_cell_counts": {v: int(np.isnan(x).sum()) for v, x in matrices.items()},
             "missing_cell_fractions": {v: float(np.isnan(x).mean()) for v, x in matrices.items()},
             "exact_profile_duplicates": {v: len(x) - len(set(row_hashes(x))) for v, x in matrices.items()},
             "mutation_total_rows": len(mutations), "mutation_filtered_nonsynonymous_rows": len(nonsyn),
             "mutation_variant_classes": sorted(NONSYNONYMOUS),
             "mutation_encoding": "Binary gene-level called nonsynonymous PASS/dot variants. Zero means no such public call in a confirmed WXS sample, not proved wild type; no gene-level coverage guarantee.",
             "gene_schema": "Identifier-valid upstream expression genes and observed nonsynonymous mutation genes define schema without using histology. Test-only variant genes have zero train variance and are excluded by fitted preprocessing.",
             "endpoint": "Pathology-derived IDC vs ILC: ONCOTREE_CODE in clinical sample table, corroborated by TUMOR_TYPE. Mixed, NOS and other histologies excluded by a predeclared rule. This is retrospective histologic subtype classification, not cancer incidence or survival prediction.",
             "label_circularity": "Label is not computed from the input expression matrix. Clinical pathology may use E-cadherin IHC, so CDH1 can reflect a diagnostic marker; removing CDH1 is a prespecified sensitivity, not a proof of independent diagnosis.",
             "upstream_normalization": "RNA is batch-normalized RSEM; RPPA is supplied log2 abundance. Upstream cohort normalization is not independently refitted and can carry cohort-level information. No supplied z-score matrices or PAM50 labels used.",
             "local_transformation": "RNA log2(x+1) is stateless. Missingness exclusion, imputation, variance filter, ANOVA and scaling are fit inside training pipelines only.",
             "raw_and_processed_publication": "Local-only raw, processed molecular data, clinical identifiers and split membership; excluded from Git. Public repository ships aggregate metrics, configuration and download scripts."}
    (output / "data_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "prepared_checksums.json").write_text(json.dumps({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir() if p.is_file()}, indent=2))
    print(f"Prepared {len(matched)} unique patients: {audit['cohort_class_counts']}; features={audit['features']}; missing={audit['missing_cell_counts']}", flush=True)
    return output


def load_data(path):
    path = Path(path)
    expected = json.loads((path / "prepared_checksums.json").read_text())
    for name, sha in expected.items():
        if hashlib.sha256((path / name).read_bytes()).hexdigest() != sha:
            raise ValueError(f"Prepared data changed: {name}")
    archive = np.load(path / "matrices.npz")
    matrices = {v: archive[v] for v in VIEWS}
    y = archive["y"]
    names = {v: pd.read_csv(path / f"{v}_features.csv").feature.to_numpy() for v in VIEWS}
    cohort = pd.read_csv(path / "cohort.csv")
    if len(cohort) != len(y) or cohort.PATIENT_ID.duplicated().any():
        raise ValueError("Prepared cohort has repeated patients or inconsistent rows")
    return matrices, y, names, cohort


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--output", default=str(ROOT / "data/processed/tcga_brca_v1"))
    prepare(p.parse_args().output)
