"""Allowlist-based private Kaggle input bundle builder and self-verifier.

Milestone 2 Owner: Mahmoud Ahmed Elgazzar (2200928)

Creates a lightweight, clean ZIP archive containing ONLY the code, configs,
minimal Kaggle dependency file, tests, and verified M1 split manifests required
to run Milestone 2 notebooks on Kaggle using the published v4 repository layout.

Explicitly EXCLUDES:
- .git/, M2_REFERENCE/, credentials, tokens, .env
- Local virtual environments (.venv/)
- Raw images/trimaps (data/raw/), heavy .npy matrices (features/)
- Model checkpoints and weight caches (*.pt, *.pth, *.ckpt)
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BUNDLE_PATH = PROJECT_ROOT / "kaggle_bundle" / "team13_m2_kaggle_bundle_v4.zip"

# Strict allowlist of files/globs included in the private Kaggle bundle
ALLOWLIST_FILES: tuple[str, ...] = (
    "src/__init__.py",
    "src/config.py",
    "src/splits.py",
    "configs/m2_defaults.json",
    "requirements-m2-kaggle.txt",
    "data/splits/train.csv",
    "data/splits/val.csv",
    "data/splits/test.csv",
    "data/splits/splits_summary.json",
)

ALLOWLIST_GLOBS: tuple[str, ...] = (
    "src/m2/*.py",
    "tests/m2_tests/*.py",
)

FORBIDDEN_FRAGMENTS: tuple[str, ...] = (
    ".git",
    "M2_REFERENCE",
    ".venv",
    "__pycache__",
    ".env",
    "kaggle.json",
    "data/raw",
    "features/",
)


def collect_allowlisted_files(root: Path = PROJECT_ROOT) -> list[Path]:
    """Collect sorted, deduplicated relative file paths matching the strict allowlist."""
    collected: set[Path] = set()
    for rel in ALLOWLIST_FILES:
        p = root / rel
        if not p.is_file():
            raise FileNotFoundError(f"Required allowlisted file missing: {p}")
        collected.add(p.relative_to(root))

    for pattern in ALLOWLIST_GLOBS:
        matched = [
            p
            for p in root.glob(pattern)
            if p.is_file() and "__pycache__" not in p.parts
        ]
        if not matched:
            raise FileNotFoundError(f"Allowlist glob matched zero files: {pattern} under {root}")
        for p in matched:
            collected.add(p.relative_to(root))

    sorted_paths = sorted(collected, key=lambda x: x.as_posix())
    for rel_path in sorted_paths:
        posix = rel_path.as_posix()
        for bad in FORBIDDEN_FRAGMENTS:
            if bad in posix:
                raise RuntimeError(f"Forbidden path detected in bundle allowlist: {posix}")
        if rel_path.suffix.lower() in (".pt", ".pth", ".ckpt", ".npy", ".jpg", ".png"):
            raise RuntimeError(f"Large binary asset not permitted in code bundle: {posix}")
    return sorted_paths


def build_kaggle_bundle(
    output_zip: Path = DEFAULT_BUNDLE_PATH,
    root: Path = PROJECT_ROOT,
) -> dict[str, object]:
    """Package the allowlisted Milestone 2 v4 files into a clean ZIP archive."""
    rel_paths = collect_allowlisted_files(root=root)
    output_zip = Path(output_zip)
    output_zip.parent.mkdir(parents=True, exist_ok=True)

    manifest_entries = []
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in rel_paths:
            abs_p = root / rel
            arcname = rel.as_posix()
            zf.write(abs_p, arcname=arcname)
            sha = hashlib.sha256(abs_p.read_bytes()).hexdigest()
            manifest_entries.append(
                {
                    "path": arcname,
                    "bytes": abs_p.stat().st_size,
                    "sha256": sha,
                }
            )
        bundle_meta = {
            "bundle_name": output_zip.name,
            "file_count": len(manifest_entries),
            "files": manifest_entries,
        }
        zf.writestr("bundle_manifest.json", json.dumps(bundle_meta, indent=2))

    return {
        "bundle_path": str(output_zip),
        "bundle_size_kb": round(output_zip.stat().st_size / 1024.0, 2),
        "file_count": len(manifest_entries),
        "files": [e["path"] for e in manifest_entries],
    }


def verify_kaggle_bundle(
    bundle_zip: Path = DEFAULT_BUNDLE_PATH,
    python_exe: str | None = None,
) -> dict[str, object]:
    """Extract the bundle into an isolated temporary directory and verify imports, tests, and splits."""
    bundle_zip = Path(bundle_zip)
    if not bundle_zip.is_file():
        raise FileNotFoundError(f"Bundle not found: {bundle_zip}")

    py = python_exe or sys.executable
    tmp_dir = Path(tempfile.mkdtemp(prefix="team13_m2_bundle_verify_"))
    try:
        with zipfile.ZipFile(bundle_zip, "r") as zf:
            names = zf.namelist()
            for name in names:
                for bad in FORBIDDEN_FRAGMENTS:
                    if bad in name:
                        raise AssertionError(f"Forbidden entry found inside bundle ZIP: {name}")
            if not any(n.startswith("tests/m2_tests/") and n.endswith(".py") for n in names):
                raise AssertionError("Bundle is missing tests/m2_tests/*.py files.")
            zf.extractall(tmp_dir)

        check_code = (
            "import sys; "
            f"sys.path.insert(0, r'{tmp_dir}'); "
            "from pathlib import Path; "
            "import src.m2.config as cfg; "
            "import src.m2.data as data; "
            "import src.m2.models as models; "
            "import src.m2.metrics as metrics; "
            "import src.m2.checkpoints as ckpt; "
            "import src.m2.train_classifiers as tc; "
            "import src.m2.hpo as hpo; "
            "import src.m2.train_semantic as ts; "
            "import src.m2.train_instance as ti; "
            "import src.m2.evaluate_test as et; "
            "import src.m2.aggregate as agg; "
            "import src.m2.demo as demo; "
            "import src.m2.reporting as rep; "
            "import src.m2.build_report as br; "
            f"manifest = data.verify_m2_splits(Path(r'{tmp_dir}')/'data'/'splits', Path(r'{tmp_dir}'), check_files=False); "
            "assert manifest['total_images'] == 7349; "
            "assert manifest['split_counts'] == {'train': 2944, 'val': 736, 'test': 3669}; "
            "print('BUNDLE_VERIFY_OK', manifest['split_fingerprint_sha256'][:16])"
        )
        proc = subprocess.run(
            [py, "-c", check_code],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Bundle verification subprocess failed (rc={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        return {
            "verified": True,
            "bundle_path": str(bundle_zip),
            "stdout": proc.stdout.strip(),
            "entries_checked": len(names),
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and verify the Milestone 2 Kaggle input bundle.")
    parser.add_argument("--output", type=str, default=str(DEFAULT_BUNDLE_PATH))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    info = build_kaggle_bundle(output_zip=Path(args.output))
    print(f"Built Kaggle bundle -> {info['bundle_path']} ({info['bundle_size_kb']} KB, {info['file_count']} files)")
    if args.verify:
        vres = verify_kaggle_bundle(bundle_zip=Path(args.output))
        print(f"Verification passed -> {vres['stdout']}")


if __name__ == "__main__":
    main()
