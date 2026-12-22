import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.metrics import f1_score, log_loss
from scripts.deployment_evidence import write_csv, write_json
from app.main import app, health
from scripts.artifacts_check import verify_manifest


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
ARTIFACTS = ROOT / "app" / "artifacts"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def _ece(y_true: np.ndarray, probabilities: np.ndarray, bins: int = 15) -> float:
    confidence = probabilities.max(axis=1)
    prediction = probabilities.argmax(axis=1)
    correct = prediction == y_true
    edges = np.linspace(0.0, 1.0, bins + 1)
    error = 0.0
    for lower, upper in zip(edges[:-1], edges[1:]):
        mask = (confidence >= lower) & (confidence < upper if upper < 1 else confidence <= upper)
        if mask.any():
            error += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(error)


def test_manifest_matches_exported_bundle():
    assert verify_manifest() == []


def test_readiness_and_structural_invariants(client):
    runtime = client.app.state.runtime
    runtime._check_structure()
    response = health(SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(runtime=None))))
    assert response.status_code == 503
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/roles").json()["roles"] == runtime.roles


@pytest.mark.parametrize("filename", ["parity_cvs.csv", "parity_jobs.csv"])
def test_preprocessing_parity(client, filename):
    runtime = client.app.state.runtime
    fixture = pd.read_csv(FIXTURES / filename)
    assert len(fixture) == 500
    actual = fixture["raw_text"].map(runtime.clean).tolist()
    assert actual == fixture["clean_text"].astype(str).tolist()


def test_golden_api_predictions_and_calibration(client):
    fixture = pd.read_parquet(FIXTURES / "cvs_test_fixture.parquet")
    config = json.loads((ARTIFACTS / "config.json").read_text(encoding="utf-8"))
    y_true = fixture["label"].to_numpy(dtype=np.int64)
    probabilities = np.empty((len(fixture), len(config["roles"])), dtype=np.float64)

    for index, raw_text in enumerate(fixture["raw_text"]):
        response = client.post("/api/analyze", json={"cv_text": raw_text})
        assert response.status_code == 200, f"Fixture row {index} was rejected"
        result = response.json()
        probabilities[index] = [result["probabilities"][role] for role in config["roles"]]
        assert len(result["top_three"]) == 3
        assert result["pair_similarity"] is None
        assert result["low_confidence"] == (
            probabilities[index].max() < config["low_conf_threshold"]
        )
        assert result["rationale_terms"] is None

    predictions = probabilities.argmax(axis=1)
    prediction_counts = np.bincount(predictions, minlength=len(config["roles"]))
    macro_f1 = float(f1_score(y_true, predictions, average="macro"))
    top1_accuracy = float(np.mean(predictions == y_true))
    top_three = np.argsort(-probabilities, axis=1, kind="stable")[:, :3]
    top3_accuracy = float(np.mean(np.any(top_three == y_true[:, None], axis=1)))
    nll = float(log_loss(y_true, probabilities, labels=np.arange(len(config["roles"]))))
    one_hot = np.eye(len(config["roles"]))[y_true]
    brier = float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))
    ece = _ece(y_true, probabilities)
    counts_by_role = {
        role: int(prediction_counts[index])
        for index, role in enumerate(config["roles"])
    }
    write_json(
        "golden_api_metrics.json",
        {
            "sample_count": len(fixture),
            "prediction_counts": counts_by_role,
            "macro_f1": macro_f1,
            "top1_accuracy": top1_accuracy,
            "top3_accuracy": top3_accuracy,
            "nll": nll,
            "multiclass_brier": brier,
            "ece_15_bins": ece,
            "reference": config["test_metrics"],
        },
    )
    prediction_rows = []
    for index, probability_row in enumerate(probabilities):
        prediction_rows.append(
            {
                "record_index": index + 1,
                "true_role": config["roles"][int(y_true[index])],
                "predicted_role": config["roles"][int(predictions[index])],
                "top1_correct": bool(predictions[index] == y_true[index]),
                "low_confidence": bool(
                    probability_row.max() < config["low_conf_threshold"]
                ),
                **{
                    f"probability_{role}": float(probability_row[role_index])
                    for role_index, role in enumerate(config["roles"])
                },
            }
        )
    write_csv(
        "golden_api_predictions.csv",
        list(prediction_rows[0]),
        prediction_rows,
    )

    expected_counts = np.array([30, 311, 479, 43, 112, 106, 47, 37, 176, 147])
    assert np.array_equal(prediction_counts, expected_counts)
    assert macro_f1 == pytest.approx(
        0.703000544137564, abs=1e-9
    )
    assert top1_accuracy == pytest.approx(0.8024193548387096, abs=1e-9)
    assert top3_accuracy == pytest.approx(
        0.9529569892473119, abs=1e-9
    )
    metrics = config["test_metrics"]["calibration_after"]
    assert nll == pytest.approx(metrics["nll"], abs=1e-6)
    assert brier == pytest.approx(metrics["multiclass_brier"], abs=1e-6)
    assert ece == pytest.approx(metrics["ece_15_bins"], abs=1e-6)


def test_pair_similarity_pipeline_on_all_paired_rows(client):
    runtime = client.app.state.runtime
    fixture = pd.read_parquet(FIXTURES / "paired_fixture.parquet")
    cvs = [runtime.clean(text) for text in fixture["Resume"].astype(str)]
    jds = [runtime.clean(text) for text in fixture["Job_Description"].astype(str)]
    direct_pairs = runtime._pair_similarity_batch(cvs, jds)
    shuffle_indices = np.random.default_rng(42).permutation(len(jds))
    shuffled_pairs = runtime._pair_similarity_batch(
        cvs, [jds[index] for index in shuffle_indices]
    )
    assert len(direct_pairs) == 300
    for pair in direct_pairs + shuffled_pairs:
        assert set(pair) == {"tfidf_cosine", "sbert_cosine"}
        assert all(np.isfinite(value) and -1 <= value <= 1 for value in pair.values())
    summary = {
        "pair_count": len(direct_pairs),
        "shuffle_seed": 42,
        "interpretation": "Pipeline diagnostic only; not a validated candidate-fit measure.",
        "signals": {},
    }
    for signal in ("tfidf_cosine", "sbert_cosine"):
        true_mean = float(np.mean([item[signal] for item in direct_pairs]))
        shuffled_mean = float(np.mean([item[signal] for item in shuffled_pairs]))
        summary["signals"][signal] = {
            "true_pair_mean": true_mean,
            "shuffled_pair_mean": shuffled_mean,
            "difference": true_mean - shuffled_mean,
        }
    write_json("pair_similarity_diagnostic.json", summary)


def test_pair_similarity_api_smoke_on_valid_paired_rows(client):
    fixture = pd.read_parquet(FIXTURES / "paired_fixture.parquet")
    runtime = client.app.state.runtime
    passing = []
    for _, row in fixture.iterrows():
        cv = str(row["Resume"])
        jd = str(row["Job_Description"])
        if len(cv.split()) >= 20 and len(jd.split()) >= 30:
            if len(runtime.clean(cv).split()) >= 10 and len(runtime.clean(jd).split()) >= 10:
                passing.append((cv, jd))
    assert len(passing) == 30
    successful = 0
    failures = []
    for cv, jd in passing:
        response = client.post("/api/analyze", json={"cv_text": cv, "jd_text": jd})
        if response.status_code != 200:
            failures.append({"status": response.status_code, "message": response.json().get("detail", "")})
            continue
        result = response.json()
        if set(result["pair_similarity"]) != {"tfidf_cosine", "sbert_cosine"} or result["skills"] is None:
            failures.append({"status": response.status_code, "message": "Missing pair similarity or skills fields."})
            continue
        assert all(
            isinstance(term, str)
            for term in result["skills"]["matched"] + result["skills"]["missing"]
        )
        successful += 1
    write_json(
        "pair_similarity_api_smoke.json",
        {
            "eligible_pairs": len(passing),
            "successful_requests": successful,
            "failure_count": len(failures),
            "failures": failures,
            "interpretation": "API smoke test only; the paired data is synthetic and 270 of 300 JDs are under the minimum length.",
        },
    )
    assert successful == 30
    assert failures == []


def test_request_validation_and_robust_inputs(client):
    valid_cv = pd.read_parquet(FIXTURES / "cvs_test_fixture.parquet").iloc[0]["raw_text"]
    requests = [
        ("blank_cv", "empty CV string", {"cv_text": ""}, 422),
        ("short_cv", "two-word CV string", {"cv_text": "too short"}, 422),
        ("oversized_cv", "string over character limit", {"cv_text": "word " * 20_000}, 422),
        ("short_jd", "short JD string", {"cv_text": "hello " * 25, "jd_text": "short JD"}, 422),
        ("wrong_type", "integer cv_text", {"cv_text": 123}, 422),
        ("missing_field", "JSON object without cv_text", {}, 422),
        ("extra_field", "JSON object with forbidden field", {"cv_text": valid_cv, "extra": "forbidden"}, 422),
        ("non_english", "non-English cleaned-empty string", {"cv_text": "你好 " * 25}, 422),
        ("emoji_only", "emoji-heavy cleaned-empty string", {"cv_text": "😀 🚀 💼 " * 25}, 422),
        ("long_token", "single 10,000-character token plus valid words", {"cv_text": ("z" * 10_000) + " " + "engineer software developer " * 10}, 200),
        ("html_script", "HTML/script-like CV string", {"cv_text": "<script>alert(1)</script> " + "engineer software developer " * 10}, 200),
        ("control_chars", "CV string with control characters", {"cv_text": "\x00\x01 " + "engineer software developer " * 10}, 200),
    ]
    result_rows = []
    for case, input_type, payload, expected_status in requests:
        response = client.post("/api/analyze", json=payload)
        try:
            body = response.json()
            detail = body.get("detail", "Accepted") if isinstance(body, dict) else body
        except ValueError:
            detail = response.text
        if not isinstance(detail, str):
            detail = json.dumps(detail, ensure_ascii=True)
        result_rows.append(
            {
                "case": case,
                "input_type": input_type,
                "http_status": response.status_code,
                "message": detail,
                "expected_status": expected_status,
                "passed": response.status_code == expected_status,
            }
        )
    malformed = client.post(
        "/api/analyze", content='{"cv_text": ', headers={"Content-Type": "application/json"}
    )
    result_rows.append(
        {
            "case": "invalid_json",
            "input_type": "malformed JSON body",
            "http_status": malformed.status_code,
            "message": malformed.json().get("detail", ""),
            "expected_status": 422,
            "passed": malformed.status_code == 422,
        }
    )
    write_csv(
        "robustness_results.csv",
        ["case", "input_type", "http_status", "message", "expected_status", "passed"],
        result_rows,
    )
    assert all(row["passed"] for row in result_rows)


def test_health_and_documentation(client):
    assert client.get("/docs").status_code == 200
    assert client.get("/").status_code == 200
