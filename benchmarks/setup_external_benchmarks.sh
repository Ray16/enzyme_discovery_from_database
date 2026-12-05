#!/usr/bin/env bash
# Reproducible local setup for external SOTA reaction-to-enzyme benchmarks.
# Everything is staged strictly under `benchmarks/external/` (gitignored;
# never committed or pushed to GitHub).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXT_DIR="${ROOT_DIR}/benchmarks/external"
PY="${PY:-$(command -v python3)}"

mkdir -p "${EXT_DIR}"

echo "=== 1. EnzymeCAGE (GENTEL-lab/EnzymeCAGE) ==="
if [ ! -d "${EXT_DIR}/EnzymeCAGE" ]; then
  git clone --depth 1 https://github.com/GENTEL-lab/EnzymeCAGE.git "${EXT_DIR}/EnzymeCAGE"
fi
mkdir -p "${EXT_DIR}/EnzymeCAGE/checkpoints/pretrain/seed_42"
if [ ! -f "${EXT_DIR}/EnzymeCAGE/checkpoints/pretrain/seed_42/epoch_19.pth" ]; then
  curl -sSL "https://huggingface.co/GENTEL-Lab/EnzymeCAGE/resolve/main/pretrain/seed_42/epoch_19.pth" \
    -o "${EXT_DIR}/EnzymeCAGE/checkpoints/pretrain/seed_42/epoch_19.pth"
fi
if [ ! -d "${EXT_DIR}/EnzymeCAGE/dataset/internal-test-set" ]; then
  echo "Downloading EnzymeCAGE dataset.zip (2.4 GB) via gdown..."
  (cd "${EXT_DIR}/EnzymeCAGE" && gdown 1MKNlF5DbaETJcWjVdXy3dh2sgGTHpmpM -O dataset.zip && unzip -q -o dataset.zip && rm -f dataset.zip)
fi

echo "=== 2. ReactZyme (WillHua127/ReactZyme + Zenodo 13635807) ==="
if [ ! -d "${EXT_DIR}/ReactZyme" ]; then
  git clone --depth 1 https://github.com/WillHua127/ReactZyme.git "${EXT_DIR}/ReactZyme"
fi
"${PY}" - <<'EOF'
import requests, zipfile
from pathlib import Path

out = Path("benchmarks/external/ReactZyme/data")
out.mkdir(parents=True, exist_ok=True)
want = {"rhea_molecules.tsv", "time_split.zip", "reaction_smi_split.zip"}
if not all((out / k).is_file() for k in want):
    d = requests.get("https://zenodo.org/api/records/13635807", timeout=20).json()
    for f in d["files"]:
        key = f["key"]
        if key in want and not (out / key).is_file():
            with requests.get(f["links"]["self"], stream=True, timeout=180) as r:
                r.raise_for_status()
                with open(out / key, "wb") as fh:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        fh.write(chunk)
        if key.endswith(".zip"):
            sub = out / Path(key).stem
            if not sub.is_dir():
                sub.mkdir(exist_ok=True)
                with zipfile.ZipFile(out / key) as zf:
                    zf.extractall(sub)
EOF

echo "=== 3. UniProt Swiss-Prot Rhea -> Pfam Map ==="
if [ ! -f "${EXT_DIR}/rhea_sprot_pfam.tsv.gz" ]; then
  curl -sS --max-time 300 \
    "https://rest.uniprot.org/uniprotkb/stream?query=reviewed:true+AND+rhea:*&fields=accession,xref_pfam,rhea&format=tsv&compressed=true" \
    -o "${EXT_DIR}/rhea_sprot_pfam.tsv.gz"
fi

echo "All external SOTA benchmarks are configured in ${EXT_DIR} (gitignored)."

# Freeze and validate all six Goldman family screens for side-by-side review.
"${PY:-python3}" "${ROOT_DIR}/benchmarks/prepare_goldman_families.py" prepare --download
