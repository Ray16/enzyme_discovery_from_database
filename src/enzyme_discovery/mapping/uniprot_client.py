"""Release-checked, SHA-256-verified HTTP snapshot client for Rhea and UniProt REST APIs."""
from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

UNIPROT_FIELDS = (
    "accession,id,reviewed,protein_name,gene_names,organism_name,organism_id,"
    "length,sequence,ec,cc_catalytic_activity,fragment,protein_existence,rhea,"
    "xref_pfam,cc_subunit,ft_transmem,ft_signal,ft_act_site"
)


class SnapshotClient:
    """Cache successful HTTP responses with SHA-256 verification and offline replay."""

    def __init__(self, cache_dir: Path | str, *, offline: bool = False):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.offline = offline
        self.session = requests.Session()
        self.session.headers["User-Agent"] = "enzyme-discovery-jcim/0.1"

    def get(self, name: str, url: str, params: dict[str, Any] | None = None) -> tuple[str, dict]:
        req_url = requests.Request("GET", url, params=params).prepare().url
        path = self.cache_dir / name
        meta_path = path.with_suffix(path.suffix + ".meta.json")
        if path.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text())
            if meta.get("requested_url") == req_url:
                if hashlib.sha256(path.read_bytes()).hexdigest() != meta.get("sha256"):
                    raise ValueError(f"Cached snapshot corrupted: {path}")
                return path.read_text(), meta
            # Avoid cache key collision for distinct URLs
            h = hashlib.sha256(req_url.encode()).hexdigest()[:10]
            path = path.with_name(f"{path.stem}_{h}{path.suffix}")
            meta_path = path.with_suffix(path.suffix + ".meta.json")
            if path.exists() and meta_path.exists():
                meta2 = json.loads(meta_path.read_text())
                if hashlib.sha256(path.read_bytes()).hexdigest() != meta2.get("sha256"):
                    raise ValueError(f"Cached snapshot corrupted: {path}")
                return path.read_text(), meta2

        if self.offline:
            raise FileNotFoundError(f"Offline snapshot missing: {path}")

        last_err: Exception | None = None
        for attempt in range(4):
            try:
                resp = self.session.get(url, params=params, timeout=(20, 90))
                resp.raise_for_status()
                body = resp.content
                meta = {
                    "requested_url": req_url,
                    "response_url": resp.url,
                    "retrieved_utc": datetime.now(timezone.utc).isoformat(),
                    "uniprot_release": resp.headers.get("X-UniProt-Release", ""),
                    "sha256": hashlib.sha256(body).hexdigest(),
                }
                tmp = path.with_suffix(path.suffix + ".partial")
                tmp.write_bytes(body)
                tmp.replace(path)
                meta_path.write_text(json.dumps(meta, indent=2) + "\n")
                return body.decode("utf-8", errors="replace"), meta
            except requests.RequestException as exc:
                last_err = exc
                time.sleep(min(2**attempt, 8))
        raise RuntimeError(f"Failed GET {req_url}: {last_err}")
