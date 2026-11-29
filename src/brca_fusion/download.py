"""Selective cBioPortal DataHub download with pinned Git LFS SHA256 checks."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import gzip
import hashlib
import json
import re
import requests
from .utils import fetch, checked_write

ROOT = Path(__file__).resolve().parents[2]
COMMIT = "18763f8eee86d4886d7210068f745f1e509498ee"
STUDY = "brca_tcga_pan_can_atlas_2018"
PREFIX = f"public/{STUDY}/"
RAW = f"https://raw.githubusercontent.com/cBioPortal/datahub/{COMMIT}/{PREFIX}"
MEDIA = f"https://media.githubusercontent.com/media/cBioPortal/datahub/{COMMIT}/{PREFIX}"
FILES = ["data_clinical_sample.txt", "data_clinical_patient.txt", "data_mrna_seq_v2_rsem.txt", "data_rppa.txt",
         "data_mutations.txt", "data_gene_panel_matrix.txt", "case_lists/cases_sequenced.txt",
         "meta_mrna_seq_v2_rsem.txt", "meta_rppa.txt", "meta_mutations.txt", "meta_study.txt", "LICENSE", "README.md"]


def download_annotations():
    path = ROOT / "data/reference/Reactome_2022.gmt"
    url = "https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=Reactome_2022"
    if not path.exists():
        old = ROOT / "data/annotations/Reactome_2022.gmt"
        checked_write(path, old.read_bytes() if old.exists() else fetch(url))
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 100 or not any("R-HSA" in line for line in lines):
        raise ValueError("Unexpected Reactome library response")
    metadata = {"library": "Reactome_2022", "url": url, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "bytes": path.stat().st_size, "pathways": len(lines), "license": "Reactome data CC0; via Enrichr; frozen 2022 library"}
    checked_write(path.with_suffix(".metadata.json"), (json.dumps(metadata, indent=2) + "\n").encode())
    print(f"Reactome verified: {len(lines)} gene sets", flush=True)


def download_study():
    folder = ROOT / "data/raw/cbioportal"
    folder.mkdir(parents=True, exist_ok=True)

    def one(name):
        pointer = fetch(RAW + name)
        if pointer.startswith(b"version https://git-lfs.github.com/spec/v1"):
            text = pointer.decode()
            expected = re.search(r"oid sha256:([0-9a-f]{64})", text)[1]
            size = int(re.search(r"size (\d+)", text)[1])
            path = folder / (name.replace("/", "_") + ".gz")
            if path.exists():
                digest = hashlib.sha256()
                n = 0
                with gzip.open(path, "rb") as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(chunk)
                        n += len(chunk)
            else:
                temporary = path.with_suffix(path.suffix + ".partial")
                if temporary.exists():
                    raise RuntimeError(f"Inspect interrupted download before retrying: {temporary}")
                digest, n = hashlib.sha256(), 0
                response = requests.get(MEDIA + name, stream=True, timeout=(15, 120))
                if response.status_code == 404:
                    response.close()
                    # DataHub stores some large LFS objects in its configured public S3 backend.
                    batch_url = "https://nsssw8k94d.execute-api.us-east-1.amazonaws.com/objects/batch"
                    batch = json.loads(fetch(batch_url, method="POST", json={"operation": "download", "transfers": ["basic"],
                                             "objects": [{"oid": expected, "size": size}]},
                                             headers={"Accept": "application/vnd.git-lfs+json", "Content-Type": "application/vnd.git-lfs+json"}))
                    action = batch["objects"][0]["actions"]["download"]
                    response = requests.get(action["href"], headers=action.get("header", {}), stream=True, timeout=(15, 120))
                    print(f"Official DataHub LFS fallback for {name}", flush=True)
                with response:
                    response.raise_for_status()
                    with temporary.open("wb") as target, gzip.GzipFile(filename="", fileobj=target, mode="wb", mtime=0, compresslevel=3) as zipped:
                        for chunk in response.iter_content(1024 * 1024):
                            digest.update(chunk)
                            n += len(chunk)
                            zipped.write(chunk)
                if digest.hexdigest() != expected or n != size:
                    raise ValueError(f"Download checksum/size mismatch: {name}; partial retained for inspection")
                temporary.rename(path)
            if digest.hexdigest() != expected or n != size:
                raise ValueError(f"Existing file differs from pinned LFS object: {path}")
            print(f"VERIFIED {name}: {n:,} original bytes; {path.stat().st_size:,} compressed", flush=True)
            return {"upstream_file": name, "path": str(path.relative_to(ROOT)).replace("\\", "/"), "url": MEDIA + name,
                    "uncompressed_bytes": size, "uncompressed_sha256": expected, "local_bytes": path.stat().st_size,
                    "local_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        path = folder / name.replace("/", "_")
        checked_write(path, pointer)
        return {"upstream_file": name, "path": str(path.relative_to(ROOT)).replace("\\", "/"), "url": RAW + name,
                "uncompressed_bytes": len(pointer), "uncompressed_sha256": hashlib.sha256(pointer).hexdigest(),
                "local_bytes": len(pointer), "local_sha256": hashlib.sha256(pointer).hexdigest()}

    with ThreadPoolExecutor(max_workers=3) as pool:
        entries = list(pool.map(one, FILES))
    manifest = {"repository": "https://github.com/cBioPortal/datahub", "commit": COMMIT, "study": STUDY, "files": entries,
                "total_uncompressed_bytes": sum(e["uncompressed_bytes"] for e in entries), "total_local_bytes": sum(e["local_bytes"] for e in entries)}
    checked_write(ROOT / "data/cbioportal_manifest.json", (json.dumps(manifest, indent=2) + "\n").encode())
    # Data provenance text is safe to track, molecular/clinical files remain ignored.
    checked_write(ROOT / "docs/UPSTREAM_DATA_LICENSE.txt", (folder / "LICENSE").read_bytes())
    print(f"Study download complete: {manifest['total_local_bytes'] / 1e6:.1f} MB compressed", flush=True)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", action="store_true")
    args = parser.parse_args()
    download_study()
    if args.annotations:
        download_annotations()
