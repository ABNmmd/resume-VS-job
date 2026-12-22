# Deployment Test Report

## Week 6 Deliverables

| Brief requirement | Implementation evidence |
|---|---|
| Integrated preprocessing, features, and selected model | `app/main.py` loads the exported cleaner, TF-IDF vectorizer, calibrated LinearSVC, and SBERT fit model. |
| Exported model and configuration | `app/artifacts/`; startup validates feature dimensions and role order. |
| Backend API | FastAPI health, roles, and analyze endpoints; Swagger at `/docs`. |
| User interface | Responsive static UI at `/` for CV-only and CV-plus-JD analysis. |
| End-to-end tests and performance | `python -m pytest -q`; separate 20-concurrent-request benchmark. |
| Testing report and deployment documentation | This report, `README.md`, PDF summary, and demo script. |

## Environment

- OS: Windows 11, Intel64 Family 6 Model 166 Stepping 0.
- Python: 3.13.17 (64-bit), `.venv`.
- Direct tested pins: NumPy 2.4.6, SciPy 1.16.3, scikit-learn 1.6.1, NLTK 3.10.4, sentence-transformers 5.7.0, PyTorch 2.7.1, FastAPI 0.115.12, Uvicorn 0.34.0, pytest 8.3.5, pandas 2.2.3, and PyArrow 19.0.1.
- The exported manifest records Python 3.13.18 and the same model-library versions. Both interpreter versions are Python 3.13.

## Request Threshold Audit

| Sample | Size | Character median / p99 / max | Minimum words | Minimum / p1 cleaned tokens | Rejected by limits |
|---|---:|---:|---:|---:|---:|
| `cvs_test` CVs | 1,488 | 1,350 / 5,446 / 7,637 | 20 | 14 / 26 | 0 |
| Real job descriptions (`parity_jobs`) | 500 | 2,460 / 8,939 / 11,981 | 38 | 28 / 40 | 0 |
| Paired resumes | 300 | 2,886 / 3,972 / 4,447 | 46 | 34 / 95 | 0 |
| Paired job descriptions | 300 | 125 / 4,312 / 4,920 | 9 | 7 / 7 | 270 |

The implemented limits remain 20 raw words and 10 cleaned tokens for a CV, 30 raw words and 10 cleaned tokens for a supplied JD, and 15,000 characters maximum for either text.

## Model and Calibration

All 1,488 raw `cvs_test` resumes were accepted by `POST /api/analyze`. The golden regression compares all ten full-precision probabilities, exact prediction counts, macro F1 and Top-3, negative log likelihood, multiclass Brier score, and 15-bin ECE.

| Measure | Reference | Tolerance | Result |
|---|---:|---:|---|
| Prediction counts in model class order | 30, 311, 479, 43, 112, 106, 47, 37, 176, 147 | Exact | Pass |
| Macro F1 | 0.703000544137564 | 1e-9 absolute | Pass |
| Top-3 accuracy | 0.9529569892473119 | 1e-9 absolute | Pass |
| NLL after calibration | 0.7087955762554498 | 1e-6 absolute | Pass |
| Multiclass Brier after calibration | 0.30546489450218484 | 1e-6 absolute | Pass |
| 15-bin ECE after calibration | 0.0675991509864404 | 1e-6 absolute | Pass |

The validated low-confidence threshold is 0.5346141396423625. The model's reported test top-one accuracy is 0.8024193548387096 and calibrated test share below the threshold is 0.1975806451612903.

## Pair Similarity and Skills

Startup checks confirmed the configured role names match the manifest's named `class_order`, model class IDs align with those roles, the vectorizer has 20,000 features, and reference artifact shapes are `(4392, 20000)` and `(4392, 384)`. Preprocessing parity passed for 500 CVs and 500 job descriptions. For each CV-JD pair, the API returns separate direct TF-IDF and SBERT cosine values; it does not combine them with the W6 retrieval alpha or label either value as fit. The 300-row pair run verifies that both direct-similarity signals execute and remain within cosine bounds. It is a pipeline diagnostic, not validation of candidate fit. The API smoke test passed for the 30 paired rows that meet the request limits.

The paired dataset is synthetic; 90% of its job descriptions are one-liners, and 270 of 300 are below the API's 30-word minimum. Only 30 rows pass the API smoke test. These results do not demonstrate hiring validity or real-world candidate fit. No overall fit percentage is displayed.

## Historical Interpretation

Week 2 proposed direct pairwise CV-JD fit. Week 6 evaluated same-role job retrieval using reference jobs and an alpha tuned for that retrieval task. The earlier reference percentile was not a validated CV-JD fit percentage. The current app preserves the useful direct cosine signals and matched/not-found terms without presenting a fit score. A calibrated percentage requires a defined rating rubric, reviewed labeled pairs, document-level train/calibration/test splits, and held-out calibration and evaluation; that work is not complete.

## Robustness and UI

The API regression covers blank, too-short, oversized, short-JD, HTML/script-like, non-English cleaned-empty, wrong-type, missing-field, malformed-JSON, extra-field, control-character, and extremely long-token inputs. The valid CV-only and CV-plus-JD flows return the required response fields. API validation errors use sanitized messages and do not echo submitted text.

Manual browser checks completed: CV+JD results, rounded approximate top-three scores, matched/missing skills, 390px and 320px layout without horizontal overflow, short-input feedback, simulated service failure, and Swagger route visibility. Screenshots: `ui_results.png`, `ui_error.png`, and `swagger.png`. Low-confidence behavior and the default `rationale_terms: null` response are covered in the golden API responses; a separate visual low-confidence screenshot was not captured.

## Performance

The latest evidence run sent 100 warmed CV-only requests in five batches of 20 concurrent requests with PyTorch intra-op and inter-op thread counts set to one. On Windows 11 / Python 3.13.17, p50 was 193.95 ms, p95 was 260.52 ms, and there were zero request errors. Full machine/package details and per-request results are in `test_results/performance_results.json` and `test_results/performance_requests.csv`. These in-process FastAPI TestClient measurements are not a production load test.

## Artifact Integrity Status

The manifest checker maps bundle paths across `app/artifacts/`, `tests/fixtures/`, and flattened `docs/reports/`, and verifies deployed files against their exported SHA-256 values. These three exports are intentionally excluded because the application does not use them:

- `label_encoder.joblib`
- `role_order.json`
- `jobs_val_labels.npy`

`config.json` remains the application's role-order source and its named roles are checked against `manifest.json`'s `class_order` at startup. The reference metadata contains all 4,392 job roles; the current pair-similarity calculation does not use the reference matrices or `jobs_val_labels.npy`. The manifest test applies this exclusion policy without changing exported hashes; all deployed files pass their manifest hashes.

## Test Status

Run `python scripts/run_evidence.py` to regenerate the complete upload-ready evidence folder. The latest `pytest -v` run passed **9 tests**. Full verbose output, `pip freeze`, 1,488-row golden CSV, metrics, pair diagnostic, 30-row API smoke result, robustness cases, benchmark output, machine details, UI checklist, and screenshots are indexed in `test_results/evidence.md`. Pytest reports one third-party Starlette/AnyIO deprecation warning.