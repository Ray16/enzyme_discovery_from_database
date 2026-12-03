#!/usr/bin/env python
"""Lightweight local HTTP server for the ModelSEED FGT Search Demo.

Security properties:
  - Binds strictly to 127.0.0.1 (never 0.0.0.0).
  - Opens SQLite in read-only URI mode (`?mode=ro`) via TransformationSearchEngine.
  - Strict allow-list of HTTP methods (GET, POST only; 405 for all others).
  - Strict HTTP security headers (CSP without unsafe-inline, X-Content-Type-Options,
    X-Frame-Options, Permissions-Policy, Referrer-Policy, Cache-Control: no-store).
  - Bounded JSON body size, per-IP sliding-window rate limiting, strict input
    validation, and generic client error messages (no stack traces or SQL errors).

TODO(security): Authentication, session management, CSRF tokens, and TLS/HTTPS
are intentionally omitted because this prototype is a read-only local scientific
demo strictly bound to loopback (127.0.0.1) with no user accounts or mutations.
If ever deployed beyond localhost, place behind an authenticated HTTPS reverse
proxy with proper session/CSRF protections.
"""
from __future__ import annotations

import argparse
import collections
import json
import logging
import os
import re
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = (APP_DIR / "static").resolve()

from enzyme_discovery.retrieval.engine import TransformationSearchEngine, ValidationError

LOGGER = logging.getLogger("fgt_search_server")

ALLOWED_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost"})
MAX_JSON_BODY_BYTES = 32 * 1024
STATIC_ALLOWLIST: dict[str, tuple[str, str]] = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/static/app.js": ("app.js", "application/javascript; charset=utf-8"),
    "/static/styles.css": ("styles.css", "text/css; charset=utf-8"),
}
TYPE_REACTIONS_PATH_RE = re.compile(r"^/api/types/(T\d{5})/reactions$")

SECURITY_HEADERS = (
    (
        "Content-Security-Policy",
        "default-src 'self'; script-src 'self'; style-src 'self'; "
        "object-src 'none'; frame-ancestors 'none'; base-uri 'self'",
    ),
    ("X-Content-Type-Options", "nosniff"),
    ("X-Frame-Options", "DENY"),
    ("Permissions-Policy", "camera=(), microphone=(), geolocation=()"),
    ("Referrer-Policy", "no-referrer"),
)


class SlidingWindowRateLimiter:
    """Thread-safe in-memory per-IP rate limiter."""

    def __init__(self, max_requests: int = 120, window_seconds: float = 60.0):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._lock = threading.Lock()
        self._hits: dict[str, collections.deque[float]] = collections.defaultdict(
            collections.deque
        )

    def allow(self, client_ip: str) -> bool:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            dq = self._hits[client_ip]
            while dq and dq[0] < cutoff:
                dq.popleft()
            if len(dq) >= self.max_requests:
                return False
            dq.append(now)
            return True


def _parse_bool(raw: str | bool | None, default: bool) -> bool:
    if isinstance(raw, bool):
        return raw
    if raw is None or raw == "":
        return default
    val = str(raw).strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    raise ValidationError("Invalid boolean parameter")


def _parse_int(raw: str | int | None, default: int, min_v: int, max_v: int) -> int:
    if raw is None or raw == "":
        return default
    try:
        val = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValidationError("Invalid integer parameter") from exc
    if val < min_v or val > max_v:
        raise ValidationError(f"Integer parameter out of bounds ({min_v}..{max_v})")
    return val


def _split_csv_param(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [tok.strip() for tok in raw.split(",") if tok.strip()]


class FGTSearchHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer holding shared read-only engine and rate limiter."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        engine: TransformationSearchEngine,
        rate_limit_rpm: int = 120,
    ):
        host, _ = server_address
        if host not in ALLOWED_LOOPBACK_HOSTS:
            raise ValueError(
                f"Refusing to bind to non-loopback host {host!r}; use 127.0.0.1"
            )
        self.engine = engine
        self.rate_limiter = SlidingWindowRateLimiter(
            max_requests=rate_limit_rpm, window_seconds=60.0
        )
        super().__init__(server_address, FGTSearchRequestHandler)


class FGTSearchRequestHandler(BaseHTTPRequestHandler):
    server: FGTSearchHTTPServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:
        LOGGER.info("%s - %s", self.client_address[0], format % args)

    def _send_security_headers(self, is_api: bool = False) -> None:
        for name, value in SECURITY_HEADERS:
            self.send_header(name, value)
        if is_api:
            self.send_header("Cache-Control", "no-store")
        else:
            self.send_header("Cache-Control", "no-cache")

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self._send_security_headers(is_api=True)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_error_json(self, status: int, message: str, extra_headers: dict[str, str] | None = None) -> None:
        body = json.dumps({"error": message}, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self._send_security_headers(is_api=True)
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _check_rate_limit(self) -> bool:
        ip = self.client_address[0] if self.client_address else "unknown"
        if not self.server.rate_limiter.allow(ip):
            self._send_error_json(
                HTTPStatus.TOO_MANY_REQUESTS,
                "Rate limit exceeded; please retry shortly",
            )
            return False
        return True

    def _serve_static(self, path: str) -> bool:
        entry = STATIC_ALLOWLIST.get(path)
        if entry is None:
            return False
        filename, content_type = entry
        safe_name = os.path.basename(filename)
        resolved = (STATIC_DIR / safe_name).resolve()
        if not str(resolved).startswith(str(STATIC_DIR) + os.sep):
            self._send_error_json(HTTPStatus.FORBIDDEN, "Forbidden")
            return True
        if not resolved.is_file():
            self._send_error_json(HTTPStatus.NOT_FOUND, "Static asset not found")
            return True
        data = resolved.read_bytes()
        self.send_response(HTTPStatus.OK)
        self._send_security_headers(is_api=False)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
        return True

    def _read_json_body(self) -> dict[str, Any]:
        ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if ctype != "application/json":
            raise ValidationError("Content-Type must be application/json")
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            raise ValidationError("Missing Content-Length header")
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ValidationError("Invalid Content-Length header") from exc
        if length < 0 or length > MAX_JSON_BODY_BYTES:
            raise PayloadTooLargeError("Request body exceeds maximum allowed size")
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValidationError("Malformed JSON request body") from exc
        if not isinstance(data, dict):
            raise ValidationError("JSON body must be an object")
        return data

    # ---- Allow-listed HTTP methods -----------------------------------
    def do_GET(self) -> None:
        if not self._check_rate_limit():
            return
        parsed = urlparse(self.path)
        path = parsed.path

        if self._serve_static(path):
            return

        qs = parse_qs(parsed.query, keep_blank_values=False)

        def _q1(key: str, default: str = "") -> str:
            vals = qs.get(key)
            return vals[0] if vals else default

        try:
            if path == "/api/health":
                self._send_json(HTTPStatus.OK, {"status": "ok"})
                return

            if path == "/api/stats":
                self._send_json(HTTPStatus.OK, self.server.engine.get_stats())
                return

            if path == "/api/types":
                res = self.server.engine.search_transformation_types(
                    query=_q1("q"),
                    transformation_id=_q1("transformation_id"),
                    ec3=_q1("ec3"),
                    include_plus=_split_csv_param(_q1("include_plus")),
                    include_minus=_split_csv_param(_q1("include_minus")),
                    cofactor_tag=_q1("cofactor_tag"),
                    direction_agnostic=_parse_bool(_q1("direction_agnostic"), True),
                    limit=_parse_int(_q1("limit"), 50, 1, 200),
                    offset=_parse_int(_q1("offset"), 0, 0, 100000),
                )
                self._send_json(HTTPStatus.OK, res)
                return

            m = TYPE_REACTIONS_PATH_RE.match(path)
            if m:
                tid = m.group(1)
                res = self.server.engine.get_transformation_reactions(
                    transformation_id=tid,
                    cofactor_tag=_q1("cofactor_tag"),
                    ec=_q1("ec"),
                    text=_q1("text"),
                    limit=_parse_int(_q1("limit"), 50, 1, 200),
                    offset=_parse_int(_q1("offset"), 0, 0, 100000),
                )
                self._send_json(HTTPStatus.OK, res)
                return

            self._send_error_json(HTTPStatus.NOT_FOUND, "Endpoint not found")
        except ValidationError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
        except Exception:
            LOGGER.exception("Unhandled error during GET %s", path)
            self._send_error_json(
                HTTPStatus.INTERNAL_SERVER_ERROR, "Internal server error"
            )

    def do_POST(self) -> None:
        if not self._check_rate_limit():
            return
        parsed = urlparse(self.path)
        path = parsed.path

        try:
            if path == "/api/classify":
                body = self._read_json_body()
                rxn_smiles = body.get("rxn_smiles")
                if not isinstance(rxn_smiles, str):
                    raise ValidationError("rxn_smiles must be a string")
                limit = _parse_int(body.get("limit"), 25, 1, 200)
                offset = _parse_int(body.get("offset"), 0, 0, 100000)
                res = self.server.engine.classify_reaction_smiles(
                    rxn_smiles=rxn_smiles, limit=limit, offset=offset
                )
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/similar":
                body = self._read_json_body()
                rxn_id = body.get("rxn_id", "")
                rxn_smiles = body.get("rxn_smiles", "")
                if rxn_id is None:
                    rxn_id = ""
                if rxn_smiles is None:
                    rxn_smiles = ""
                if not isinstance(rxn_id, str) or not isinstance(rxn_smiles, str):
                    raise ValidationError("rxn_id and rxn_smiles must be strings")
                metric = body.get("metric", "hybrid")
                if not isinstance(metric, str):
                    raise ValidationError("metric must be a string")
                top_k = _parse_int(body.get("top_k"), 20, 1, 100)
                same_cofactor = _parse_bool(body.get("same_cofactor"), False)
                broaden = _parse_bool(body.get("broaden"), False)
                strip_cofactors = _parse_bool(body.get("strip_cofactors"), False)
                include_wildcards = _parse_bool(body.get("include_wildcards"), False)
                energy_coupling = body.get("energy_coupling", "") or ""
                if not isinstance(energy_coupling, str):
                    raise ValidationError("energy_coupling must be a string")
                exclude_uncoupled_hydrolysis = _parse_bool(
                    body.get("exclude_uncoupled_hydrolysis"), False
                )
                exclude_self_condensation = _parse_bool(
                    body.get("exclude_self_condensation"), False
                )
                raw_msr = body.get("min_size_ratio", 0.0)
                try:
                    min_size_ratio = float(raw_msr) if raw_msr not in (None, "") else 0.0
                except (TypeError, ValueError) as exc:
                    raise ValidationError("min_size_ratio must be a float in [0, 1]") from exc
                raw_mse = body.get("max_size_expansion")
                try:
                    max_size_expansion = float(raw_mse) if raw_mse not in (None, "") else None
                except (TypeError, ValueError) as exc:
                    raise ValidationError("max_size_expansion must be a positive float") from exc
                res = self.server.engine.search_similar_reactions(
                    rxn_id=rxn_id,
                    rxn_smiles=rxn_smiles,
                    metric=metric,
                    top_k=top_k,
                    same_cofactor=same_cofactor,
                    broaden=broaden,
                    strip_cofactors=strip_cofactors,
                    include_wildcards=include_wildcards,
                    energy_coupling=energy_coupling,
                    exclude_uncoupled_hydrolysis=exclude_uncoupled_hydrolysis,
                    min_size_ratio=min_size_ratio,
                    max_size_expansion=max_size_expansion,
                    exclude_self_condensation=exclude_self_condensation,
                )
                self._send_json(HTTPStatus.OK, res)
                return

            self._send_error_json(HTTPStatus.NOT_FOUND, "Endpoint not found")
        except PayloadTooLargeError as exc:
            self._send_error_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, str(exc))
        except ValidationError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
        except Exception:
            LOGGER.exception("Unhandled error during POST %s", path)
            self._send_error_json(
                HTTPStatus.INTERNAL_SERVER_ERROR, "Internal server error"
            )

    def _method_not_allowed(self) -> None:
        self._send_error_json(
            HTTPStatus.METHOD_NOT_ALLOWED,
            "Method not allowed",
            extra_headers={"Allow": "GET, POST"},
        )

    def do_PUT(self) -> None:
        self._method_not_allowed()

    def do_DELETE(self) -> None:
        self._method_not_allowed()

    def do_PATCH(self) -> None:
        self._method_not_allowed()

    def do_TRACE(self) -> None:
        self._method_not_allowed()

    def do_OPTIONS(self) -> None:
        self._method_not_allowed()

    def do_HEAD(self) -> None:
        self._method_not_allowed()


class PayloadTooLargeError(Exception):
    """Raised when an HTTP request body exceeds MAX_JSON_BODY_BYTES."""


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    db_path: Path | None = None,
    fp_path: Path | None = None,
    rate_limit_rpm: int = 120,
) -> FGTSearchHTTPServer:
    engine = TransformationSearchEngine(db_path=db_path, fp_path=fp_path, read_only=True)
    return FGTSearchHTTPServer((host, port), engine=engine, rate_limit_rpm=rate_limit_rpm)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    ap = argparse.ArgumentParser(description="Run local ModelSEED FGT Search Demo")
    ap.add_argument("--host", default="127.0.0.1", help="Loopback host only (127.0.0.1)")
    ap.add_argument("--port", type=int, default=8765, help="Port to listen on (default: 8765)")
    ap.add_argument("--db", type=Path, default=Path("data/transformation_search.db"))
    ap.add_argument("--fp", type=Path, default=Path("data/fingerprints.npz"))
    ap.add_argument("--rate-limit", type=int, default=120, help="Max requests/min per IP")
    args = ap.parse_args()

    srv = create_server(
        host=args.host,
        port=args.port,
        db_path=args.db,
        fp_path=args.fp,
        rate_limit_rpm=args.rate_limit,
    )
    LOGGER.info("Serving ModelSEED FGT Search Demo on http://%s:%d", args.host, args.port)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        srv.engine.close()


if __name__ == "__main__":
    main()
