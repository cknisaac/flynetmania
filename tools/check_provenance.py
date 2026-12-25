"""Scan a repository or directory for FlyNet - Mania (formerly Rhythm Swarm) provenance and fingerprints.

Checks three independent layers:
  1. Explicit Layer 1 attribution to @cknisaac.
  2. Discreet Layer 2 provenance metadata (RS-CKNISAAC-FAFB783-MANC123).
  3. Structural Layer 3 code/architecture fingerprints unique to FlyNet - Mania
     (detects copied code even if comments, docstrings, and README are stripped).

Usage:
    python tools/check_provenance.py [target_dir] [--json]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

__author__ = "@cknisaac"
__provenance__ = "RS-CKNISAAC-FAFB783-MANC123"

PROVENANCE_ID = "RS-CKNISAAC-FAFB783-MANC123"

SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".cache",
    ".flyvis",
    "node_modules",
    "runs",
    ".mypy_cache",
    ".ruff_cache",
}

SCAN_EXTS = {
    ".py",
    ".md",
    ".txt",
    ".json",
    ".jsonl",
    ".yaml",
    ".yml",
    ".toml",
    ".cfg",
    ".ini",
    ".html",
    ".js",
    ".ts",
    ".cs",
    ".ipynb",
}

MAX_FILE_BYTES = 2 * 1024 * 1024  # 2 MiB per file

LAYER1_MARKERS = (
    "@cknisaac",
    "github.com/cknisaac/flynetmania",
    "cknisaac.github.io/flynetmania",
    "github.com/cknisaac/rhythm-swarm",
    "cknisaac.github.io/rhythm-swarm",
)

LAYER2_MARKERS = (
    PROVENANCE_ID,
    "__provenance__",
)

# Distinctive FlyNet - Mania classes, constants, and biophysical signatures.
# These remain intact even if docstrings/comments/README are stripped.
LAYER3_FINGERPRINTS = (
    "MotorEligibleBrain",
    "Wave2EligiblePlasticity",
    "Stage3Bridge",
    "PureBio139kBrain",
    "PURE_BIO_POSTURE_DG_DSK_HOLD",
    "PINNACLE_G_DN_VEC",
    "PINNACLE_MB_EXC_SCALE",
    "transduce_audio_arista",
    "compute_coba_optic_v2_streams",
    "sample_microsaccadic_boxeye",
    "mi4_body_ceil_s",
    "tap_suppress_tau_ms",
    "mb_necessity",
    "DNp42_L",
    "DNg13_L",
    "DNa03_R",
    "DNa02_R",
)

DN_QUARTET = ("DNp42_L", "DNg13_L", "DNa03_R", "DNa02_R")


def iter_candidate_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for name in sorted(filenames):
            p = Path(dirpath) / name
            if p.suffix.lower() not in SCAN_EXTS:
                continue
            try:
                if p.stat().st_size > MAX_FILE_BYTES:
                    continue
            except OSError:
                continue
            files.append(p)
    return files


def scan_repository(target: Path, *, exclude_self: bool = True) -> dict:
    root = target.resolve()
    self_path = Path(__file__).resolve()

    l1_hits: dict[str, list[str]] = {m: [] for m in LAYER1_MARKERS}
    l2_hits: dict[str, list[str]] = {m: [] for m in LAYER2_MARKERS}
    l3_hits: dict[str, list[str]] = {m: [] for m in LAYER3_FINGERPRINTS}

    scanned_files = 0
    for path in iter_candidate_files(root):
        if exclude_self and path.resolve() == self_path:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        scanned_files += 1
        rel = path.relative_to(root).as_posix()

        for marker in LAYER1_MARKERS:
            if marker in text:
                l1_hits[marker].append(rel)
        for marker in LAYER2_MARKERS:
            if marker in text:
                l2_hits[marker].append(rel)
        for fp in LAYER3_FINGERPRINTS:
            if fp in text:
                l3_hits[fp].append(rel)

    l1_found = {k: v for k, v in l1_hits.items() if v}
    l2_found = {k: v for k, v in l2_hits.items() if v}
    l3_found = {k: v for k, v in l3_hits.items() if v}

    has_dn_quartet = all(k in l3_found for k in DN_QUARTET)
    l1_credit = bool(l1_found)
    l2_present = PROVENANCE_ID in l2_found
    l3_count = len(l3_found)

    if l2_present or l3_count >= 5 or (has_dn_quartet and l3_count >= 3):
        verdict = "ORIGINAL_OR_CREDITED" if l1_credit else "UNCREDITED_DERIVATIVE"
    elif l3_count >= 1 or l1_credit:
        verdict = "PARTIAL_OVERLAP"
    else:
        verdict = "NO_MATCH"

    return {
        "target": str(root),
        "scanned_files": scanned_files,
        "verdict": verdict,
        "layer1_credit_present": l1_credit,
        "layer2_provenance_id_present": l2_present,
        "layer3_fingerprint_count": l3_count,
        "layer3_fingerprint_total": len(LAYER3_FINGERPRINTS),
        "dn_quartet_complete": has_dn_quartet,
        "layer1_hits": {k: len(v) for k, v in l1_found.items()},
        "layer2_hits": l2_found,
        "layer3_hits": {k: len(v) for k, v in l3_found.items()},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check a directory for FlyNet - Mania (@cknisaac) provenance and fingerprints."
    )
    parser.add_argument(
        "target",
        nargs="?",
        default=".",
        help="Path to the repository or directory to scan (default: current directory).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )
    parser.add_argument(
        "--include-self",
        action="store_true",
        help="Include tools/check_provenance.py itself in scan counts.",
    )
    args = parser.parse_args(argv)

    target = Path(args.target)
    if not target.exists():
        print(f"Error: target path does not exist: {target}", file=sys.stderr)
        return 2

    report = scan_repository(target, exclude_self=not args.include_self)

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"Target:  {report['target']}")
        print(f"Scanned: {report['scanned_files']} text/source files")
        print(f"Verdict: {report['verdict']}")
        print(
            f"Layer 1 (Explicit @cknisaac credit): "
            f"{'PRESENT' if report['layer1_credit_present'] else 'MISSING'} "
            f"{report['layer1_hits']}"
        )
        print(
            f"Layer 2 (Discreet provenance tag {PROVENANCE_ID}): "
            f"{'PRESENT' if report['layer2_provenance_id_present'] else 'MISSING'} "
            f"({len(report['layer2_hits'].get(PROVENANCE_ID, []))} files)"
        )
        print(
            f"Layer 3 (Structural fingerprints): "
            f"{report['layer3_fingerprint_count']}/{report['layer3_fingerprint_total']} matched "
            f"(4K DN quartet={'YES' if report['dn_quartet_complete'] else 'NO'})"
        )
        if report["layer2_hits"].get(PROVENANCE_ID):
            print("  Layer 2 files:", ", ".join(report["layer2_hits"][PROVENANCE_ID]))

    return 1 if report["verdict"] == "UNCREDITED_DERIVATIVE" else 0


if __name__ == "__main__":
    raise SystemExit(main())
