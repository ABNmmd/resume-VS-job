---
title: Resume Role and Job Fit Analyzer
emoji: 📄
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# Resume Role and Job Fit Analyzer

A local FastAPI app that ranks a resume against ten technology role profiles. You can paste resume text or upload a PDF, then optionally add a job description to see separate wording and skill signals.

## Features

- Upload a text based PDF (up to 10 MB and 30 pages), or paste resume text.
- Review the text extracted from an uploaded PDF after analysis.
- View three leading role matches and an optional explanation of key resume signals.
- Compare a resume with a job description using separate keyword and meaning similarity values, plus matched and missing skills.
- Run the exported model locally; submitted text is not written to application files or logged by the app.

Scanned, image-only PDFs need OCR before upload. The app does not run OCR. Password-protected PDFs must be unlocked first. PDF text extraction and analysis happen in memory. The extracted text is returned to the browser so it can be reviewed.

## Run locally

Use Python 3.13. In PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000`. Interactive API documentation is at `http://127.0.0.1:8000/docs`.

The first startup loads the local model and checks its artifacts. `GET /api/health` returns `503` while startup is incomplete or unsuccessful, then `200` when ready. Startup may also ensure required NLTK resources are available.

## Deploy to Hugging Face Spaces

Create a new Space, choose **Docker**, then upload the deployment files and `app/` directory. The Space metadata above declares Docker and port `7860`; the included Dockerfile installs only the runtime dependencies, uses the CPU-only PyTorch wheel, installs NLTK data at build time, and runs FastAPI on `0.0.0.0:7860`. Keep `app/artifacts/` in the Space repository because startup loads the model from that folder. The bundle is about 113 MB. The `hf upload` command below uploads only the Docker app files and model bundle, leaving tests and reports out of the Space.

After creating the Space, activate the project virtual environment and authenticate with `hf auth login`. Then replace `YOUR-USERNAME/SPACE-NAME` in this command and run it from the project root:

```powershell
hf upload YOUR-USERNAME/SPACE-NAME . --repo-type space --include "README.md" --include "Dockerfile" --include ".dockerignore" --include "requirements-space.txt" --include "app/**" --commit-message "Deploy resume analyzer"
```

Use CPU Basic hardware to avoid hourly compute charges; this app runs inference on CPU and does not need a GPU. Hugging Face currently lists CPU Basic as free, but creating a Docker Space on a personal account requires a paid plan. Check your account's Spaces eligibility and billing page before creating it. Free CPU Spaces sleep after about 48 hours without use and wake when visited. The first container start loads the model and warms preprocessing, so readiness can take longer than ordinary requests. Check the Space build and runtime logs if the build fails or `/api/health` stays unavailable. See Hugging Face's [Docker Space setup](https://huggingface.co/docs/hub/spaces-sdks-docker), [hardware and billing details](https://huggingface.co/docs/hub/spaces-gpus), and [Space overview](https://huggingface.co/docs/hub/spaces-overview).

## API

| Method and route | Purpose |
|---|---|
| `GET /api/health` | Runtime readiness |
| `GET /api/roles` | Role labels in model order |
| `POST /api/analyze` | Analyze pasted resume text and optional job description |
| `POST /api/analyze-pdf` | Upload a PDF and analyze its extracted text |
| `/docs` | Swagger UI |

Text analysis accepts JSON:

```json
{
  "cv_text": "Resume text with at least 20 words.",
  "jd_text": "Optional job description with at least 30 words.",
  "explain": false
}
```

For PDF analysis, send `multipart/form-data` with `file` (PDF), optional `jd_text`, and optional boolean `explain`. The response contains the same analysis fields as `/api/analyze`, plus `extracted_text` for review.

Both routes require at least 20 raw words and 10 cleaned tokens in the resume. A supplied job description needs at least 30 raw words and 10 cleaned tokens. Text is limited to 15,000 characters. PDF uploads are also limited to 10 MB and 30 pages. The service rejects unreadable, encrypted, or text-empty PDFs with a user-facing error.

Role values are calibrated model outputs, shown as approximate rounded distributions. When a job description is provided, keyword overlap (TF-IDF cosine) and meaning similarity (SBERT cosine) are returned independently; they are not combined into a fit percentage or hiring decision. Matched and missing terms are lexical signals, not a complete skills assessment.

## Model and artifacts

The deployed model, preprocessing code, configuration, reference data, and skill lexicons are under `app/artifacts/`. Parity and golden fixtures are under `tests/fixtures/`. The app loads the exported model and does not train or update it at runtime. Startup checks that configured role order matches the manifest and validates model and reference shapes.

## Checks and generated evidence

Run the test suite with:

```powershell
python -m pytest -q
```

To capture verbose test output, the installed package list, and benchmark results locally, run:

```powershell
python scripts/run_evidence.py
```

That command writes generated files to `docs/reports/test_results/`. This directory is ignored by Git because it contains machine-specific logs, package snapshots, and generated test data. It is not required to run the app or tests. The test report and generated evidence files are optional documentation artifacts; the README does not link to files that may not be committed.
