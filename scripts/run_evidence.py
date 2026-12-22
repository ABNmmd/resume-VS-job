import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Sequence


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "reports" / "test_results"


def _capture(command: Sequence[str], filename: str) -> int:
    RESULTS.mkdir(parents=True, exist_ok=True)
    output_path = RESULTS / filename
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    with output_path.open("w", encoding="utf-8") as output:
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            output.write(line)
    return process.wait()


def _load_json(filename: str) -> dict:
    path = RESULTS / filename
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _robustness_table() -> str:
    path = RESULTS / "robustness_results.csv"
    if not path.exists():
        return "No robustness CSV was produced."
    with path.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    lines = ["| Case | Input type | HTTP | Message | Result |", "|---|---|---:|---|---|"]
    for row in rows:
        message = row["message"].replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {row['case']} | {row['input_type']} | {row['http_status']} | {message} | {'Pass' if row['passed'] == 'True' else 'Fail'} |"
        )
    return "\n".join(lines)


def _build_markdown(pytest_exit: int, performance_exit: int) -> None:
    golden = _load_json("golden_api_metrics.json")
    pair = _load_json("pair_similarity_diagnostic.json")
    smoke = _load_json("pair_similarity_api_smoke.json")
    performance = _load_json("performance_results.json")
    roles = golden.get("prediction_counts", {})
    counts = ", ".join(f"{role}: {count}" for role, count in roles.items()) or "Not recorded"
    signals = pair.get("signals", {})
    pair_table = ["| Signal | True-pair mean | Shuffled-pair mean | Difference |", "|---|---:|---:|---:|"]
    for signal, values in signals.items():
        pair_table.append(
            f"| {signal} | {values['true_pair_mean']:.6f} | {values['shuffled_pair_mean']:.6f} | {values['difference']:.6f} |"
        )
    if not signals:
        pair_table.append("| No data | Not recorded | Not recorded | Not recorded |")

    machine = performance.get("machine", {})
    packages = machine.get("packages", {})
    package_table = ["| Package | Version |", "|---|---|"]
    package_table.extend(f"| {name} | {version} |" for name, version in packages.items())
    if not packages:
        package_table.append("| No package data | Not recorded |")

    screenshots = []
    for filename in ("ui_results.png", "swagger.png", "ui_error.png"):
        path = RESULTS / filename
        screenshots.append(f"- [{filename}]({filename})" if path.exists() else f"- {filename}: not captured")

    report = f"""# Deployment Test Evidence

## Run

- Command: `python scripts/run_evidence.py` (runs `python -m pytest -v`, `pip freeze`, and the performance script).
- Pytest exit code: `{pytest_exit}`; see [full verbose output](pytest_verbose.txt).
- Performance script exit code: `{performance_exit}`; see [captured output](performance_console.txt).
- Installed environment: [pip freeze](pip_freeze.txt).

## Golden API

- Rows: {golden.get('sample_count', 'Not recorded')}.
- Macro F1: {golden.get('macro_f1', 'Not recorded')}.
- Top-1: {golden.get('top1_accuracy', 'Not recorded')}.
- Top-3: {golden.get('top3_accuracy', 'Not recorded')}.
- NLL: {golden.get('nll', 'Not recorded')}.
- Multiclass Brier: {golden.get('multiclass_brier', 'Not recorded')}.
- ECE (15 bins): {golden.get('ece_15_bins', 'Not recorded')}.
- Prediction counts: {counts}.
- Per-record true/predicted roles, confidence flag, and all 10 full-precision probabilities: [golden API CSV](golden_api_predictions.csv).

## Pair Diagnostic

{pair.get('interpretation', 'No pair diagnostic was recorded.')}

- Pair rows: {pair.get('pair_count', 'Not recorded')}; shuffle seed: {pair.get('shuffle_seed', 'Not recorded')}.

{chr(10).join(pair_table)}

API smoke test: {smoke.get('successful_requests', 0)} successful of {smoke.get('eligible_pairs', 0)} eligible rows; {smoke.get('failure_count', 0)} errors. See [smoke-test JSON](pair_similarity_api_smoke.json).

The paired sample is synthetic; 270 of 300 JDs are below the API's 30-word minimum. These results are pipeline diagnostics, not evidence of candidate fit or hiring validity.

## Robustness

{_robustness_table()}

## Performance and Machine

- Requests: {performance.get('request_count', 'Not recorded')} at concurrency {performance.get('concurrency', 'Not recorded')} over {performance.get('batches', 'Not recorded')} batches.
- p50: {performance.get('p50_ms', 'Not recorded')} ms; p95: {performance.get('p95_ms', 'Not recorded')} ms; errors: {performance.get('error_count', 'Not recorded')}.
- CPU: {machine.get('cpu_model', 'Not recorded')}; logical cores: {machine.get('logical_cores', 'Not recorded')}.
- RAM: {machine.get('ram_bytes', 'Not recorded')} bytes; OS: {machine.get('os', 'Not recorded')}.
- Python: {machine.get('python', 'Not recorded')}.
- PyTorch threads: intra-op {machine.get('torch_intra_op_threads', 'Not recorded')}, inter-op {machine.get('torch_inter_op_threads', 'Not recorded')}.

{chr(10).join(package_table)}

- Per-request timing/status: [performance CSV](performance_requests.csv).
- Full benchmark data: [performance JSON](performance_results.json).

## UI Checklist

See [the six-check manual UI checklist](ui_checklist.md).

## Screenshots

{chr(10).join(screenshots)}
"""
    (RESULTS / "evidence.md").write_text(report, encoding="utf-8")


def main() -> int:
    RESULTS.mkdir(parents=True, exist_ok=True)
    pytest_exit = _capture(
        [sys.executable, "-m", "pytest", "-v"], "pytest_verbose.txt"
    )
    freeze_exit = _capture([sys.executable, "-m", "pip", "freeze"], "pip_freeze.txt")
    performance_exit = _capture(
        [sys.executable, "scripts/performance.py"], "performance_console.txt"
    )

    for filename in ("ui_results.png", "swagger.png", "ui_error.png"):
        source = ROOT / "docs" / "reports" / filename
        if source.is_file():
            shutil.copy2(source, RESULTS / filename)

    if not (RESULTS / "ui_checklist.md").exists():
        (RESULTS / "ui_checklist.md").write_text(
            "# UI Checklist\n\n| Check | Result |\n|---|---|\n"
            "| CV only | Not run |\n| CV plus JD | Not run |\n| Low confidence | Not run |\n"
            "| Invalid/short input | Not run |\n| Too-long input | Not run |\n| Service error | Not run |\n",
            encoding="utf-8",
        )

    (RESULTS / "pytest_exit_code.txt").write_text(f"{pytest_exit}\n", encoding="utf-8")
    (RESULTS / "pip_freeze_exit_code.txt").write_text(f"{freeze_exit}\n", encoding="utf-8")
    (RESULTS / "performance_exit_code.txt").write_text(f"{performance_exit}\n", encoding="utf-8")
    _build_markdown(pytest_exit, performance_exit)
    return pytest_exit or performance_exit or freeze_exit


if __name__ == "__main__":
    raise SystemExit(main())