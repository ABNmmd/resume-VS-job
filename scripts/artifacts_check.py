import hashlib
import json
from pathlib import Path, PurePosixPath


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "app" / "artifacts" / "manifest.json"

# The exported bundle is split across app/artifacts, tests/fixtures, and docs/reports.
# Its reports/ directory is flattened into docs/reports in this repository.
_REPORT_FILES = {
    "calibration_metrics.json",
    "labels_splits.npz",
    "skills_lexicon_original.json",
    "week5_config.json",
    "label_encoder.joblib",
    "role_order.json",
    "jobs_val_labels.npy",
}
_FIXTURE_FILES = {
    "parity_jobs.csv",
    "parity_cvs.csv",
    "cvs_test_fixture.parquet",
    "paired_fixture.parquet",
}
_INTENTIONALLY_OMITTED = {
    "label_encoder.joblib",
    "role_order.json",
    "jobs_val_labels.npy",
}


def _candidate_paths(relative_name: str) -> list[Path]:
    relative = PurePosixPath(relative_name)
    if relative.parts[0] == "reports":
        return [ROOT / "docs" / "reports" / Path(*relative.parts[1:])]
    if relative_name in _REPORT_FILES:
        return [ROOT / "docs" / "reports" / relative.name]
    if relative_name in _FIXTURE_FILES:
        return [ROOT / "tests" / "fixtures" / relative.name]
    return [ROOT / "app" / "artifacts" / Path(*relative.parts)]


def verify_manifest() -> list[str]:
    """Verify deployed manifest files, excluding unused deployment exports."""
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    errors = []
    for relative_name, expected_hash in manifest["files_sha256"].items():
        candidates = [path for path in _candidate_paths(relative_name) if path.is_file()]
        if not candidates:
            if relative_name in _INTENTIONALLY_OMITTED:
                continue
            errors.append(f"missing: {relative_name}")
            continue
        if not any(
            hashlib.sha256(path.read_bytes()).hexdigest() == expected_hash
            for path in candidates
        ):
            errors.append(f"sha256 mismatch: {relative_name}")
    return errors
