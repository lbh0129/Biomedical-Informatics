"""Network and statistical helpers; never silently overwrite differing bytes."""
from pathlib import Path
import time
import numpy as np
import pandas as pd
import requests
from scipy.stats import hypergeom


def fetch(url, method="GET", **kwargs):
    for attempt in range(3):
        try:
            response = requests.request(method, url, timeout=(15, 90), **kwargs)
            response.raise_for_status()
            return response.content
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


def checked_write(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise RuntimeError(f"Refusing to overwrite different existing data: {path}")
        return
    temporary = path.with_suffix(path.suffix + ".partial")
    if temporary.exists():
        raise RuntimeError(f"Inspect interrupted write: {temporary}")
    temporary.write_bytes(payload)
    temporary.rename(path)


def bh_adjust(pvalues):
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    result = np.empty_like(adjusted)
    result[order] = np.minimum(adjusted, 1)
    return result


def ora(selected, background, pathways):
    universe, records = set(background), []
    query = set(selected) & universe
    for term, genes in pathways.items():
        genes = set(genes) & universe
        if not 5 <= len(genes) <= 500:
            continue
        overlap = query & genes
        records.append({"pathway": term, "background_n": len(universe), "query_n": len(query),
                        "pathway_in_background_n": len(genes), "overlap_n": len(overlap),
                        "overlap_symbols": ";".join(sorted(overlap)),
                        "p_value": float(hypergeom.sf(len(overlap) - 1, len(universe), len(genes), len(query))),
                        "fold_enrichment": (len(overlap) / len(query)) / (len(genes) / len(universe)) if query else 0})
    if not records:
        raise ValueError("No eligible pathways for ORA")
    result = pd.DataFrame(records)
    result["fdr_bh"] = bh_adjust(result.p_value)
    return result.sort_values(["fdr_bh", "p_value", "pathway"])
