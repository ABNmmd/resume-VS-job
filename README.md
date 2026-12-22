# resume-VS-job

## Run locally

Use Python 3.13. The validated workspace interpreter was Python 3.13.17 on Windows 11.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --reload
```

Open the app at `http://127.0.0.1:8000`. Swagger is at `/docs`. Run automated checks with:

```powershell
python -m pytest -q
```

Run `python scripts/run_evidence.py` to execute `pytest -v`, capture `pip freeze`, run the performance benchmark, and generate the evidence bundle in `docs/reports/test_results/`. Its main summary is `evidence.md`; raw test output, golden predictions, robustness rows, pair diagnostics, machine details, performance records, and screenshots are saved alongside it.

## Runtime bundle

The selected Option B LinearSVC, 20,000-feature TF-IDF vectorizer, calibrated temperature, preprocessing module, Sentence-BERT model, fit references, and skill lexicons are in `app/artifacts/`. The repository-split parity and golden fixtures are in `tests/fixtures/`; evaluation metadata and reports are in `docs/reports/`.

The app validates structure during startup, ensures the required NLTK resources are available, warms preprocessing, and loads the local model before `/api/health` returns 200. It does not retrain the model. `config.json` is the application's role-order source and is checked against the manifest's named `class_order`. `label_encoder.joblib`, `role_order.json`, and `jobs_val_labels.npy` are intentionally excluded: they are unused by the application, and their needed information is already available in configuration or reference metadata. The manifest checker applies this explicit exclusion policy while verifying deployed files. The checked runtime pins include NumPy 2.4.6, SciPy 1.16.3, scikit-learn 1.6.1, NLTK 3.10.4, sentence-transformers 5.7.0, PyTorch 2.7.1, FastAPI 0.115.12, and Uvicorn 0.34.0.

## API

- `GET /api/health`: 503 until runtime loading and warm-up succeed; then 200.
- `GET /api/roles`: roles in model class order.
- `POST /api/analyze`: accepts `cv_text`, optional `jd_text`, and optional boolean `explain` (default `false`). Extra fields are rejected.
- `/docs`: Swagger/OpenAPI.

Request limits are 20 raw words and 10 cleaned tokens minimum for CVs; 30 raw words and 10 cleaned tokens minimum for a supplied job description; 15,000 characters maximum per text. Role scores are calibrated model outputs, shown as rounded approximations. With a JD, the API returns separate TF-IDF and SBERT CV-JD cosine similarities plus matched and not-found JD terms. These signals have different scales and are not combined or presented as a fit percentage. SBERT encodes no more than six 150-word chunks; TF-IDF uses the complete accepted text.

```json
{
	"cv_text": "Paste at least 20 words of resume text here.",
	"jd_text": "Optionally paste at least 30 words of job description text here.",
	"explain": false
}
```

Submitted CV and job-description text is not logged. The API does not claim to identify a user's language; it checks whether enough usable English tokens remain after the exported cleaner runs.

## Validation evidence

See the [deployment test report](docs/reports/testing_report.md), [final PDF](docs/reports/final_deployment_report.pdf), [test evidence bundle](docs/reports/test_results/evidence.md), and [demo script](docs/demo_script.md). UI and Swagger screenshots are in `docs/reports/` and are copied into the evidence bundle when it is generated.