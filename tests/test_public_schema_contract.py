"""Public schema & artifact hygiene contract tests (safe for public CI)."""
from __future__ import annotations

import json
import re
import struct
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

EXPECTED_PUBLIC_CHANNELS = [
    "log_ret_5m",
    "parkinson_vol_5m",
    "log_vol_usd",
    "funding_bp_8h",
    "log_rv_1m_5m",
    "basis_bp",
    "log_oi_usd",
    "oi_delta_1h",
    "ret_1h",
    "ret_24h",
    "local_vol_log",
    "is_us_cash",
    "is_weekend",
    "tod_sin",
    "tod_cos",
    "dow_sin",
    "dow_cos",
]

GENERIC_FORBIDDEN_RE = [
    re.compile(r"/mnt/[a-zA-Z0-9_-]+"),
    re.compile(r"/home/[a-zA-Z0-9_-]+"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"sk_(live|test)_[A-Za-z0-9]{16,}"),
]


def test_config_matches_exact_17_public_channels():
    cfg = json.loads((REPO / "weights" / "config.json").read_text(encoding="utf-8"))
    assert cfg["architecture"]["c_total"] == 17
    assert cfg["architecture"]["c_target"] == 3
    assert cfg["architecture"]["use_cond_shock"] is False
    assert cfg["channels"]["all"] == EXPECTED_PUBLIC_CHANNELS
    assert len(cfg["assets"]) == 58
    assert cfg["license_code"] == "Apache-2.0"
    assert cfg["license_weights"] == "CC-BY-NC-4.0"


def test_no_local_paths_or_tokens_in_repo():
    for p in REPO.rglob("*"):
        if not p.is_file() or ".git" in p.parts or p.suffix in {".safetensors", ".pt", ".pyc"}:
            continue
        if p.name == "test_public_schema_contract.py":
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        for pat in GENERIC_FORBIDDEN_RE:
            m = pat.search(text)
            assert m is None, f"Forbidden pattern {pat.pattern!r} matched in {p.relative_to(REPO)}: {m.group(0)!r}"


def test_safetensors_header_contract_when_present():
    sf_path = REPO / "weights" / "model.safetensors"
    if not sf_path.exists():
        return
    with sf_path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    meta = hdr.get("__metadata__", {})
    assert meta.get("license") == "CC-BY-NC-4.0"
    assert hdr["ctx_in.weight"]["shape"] == [256, 34]
    assert hdr["fut_in.weight"]["shape"] == [256, 3]
    assert hdr["norm_mean"]["shape"] == [58, 17]
    assert hdr["norm_std"]["shape"] == [58, 17]
