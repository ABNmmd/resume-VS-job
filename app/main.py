import importlib.util
import logging
import os
from io import BytesIO
import json
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import nltk
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, StrictBool, StrictStr
from scipy.special import softmax
from scipy.sparse import load_npz


ROOT = Path(__file__).resolve().parents[1]
LOGGER = logging.getLogger(__name__)
ARTIFACTS = ROOT / "app" / "artifacts"
STATIC = ROOT / "app" / "static"
MAX_CHARACTERS = 15_000
MAX_PDF_BYTES = 10 * 1024 * 1024
MAX_PDF_PAGES = 30
MIN_CV_WORDS = 20
MIN_JD_WORDS = 30
MIN_CLEAN_TOKENS = 10
EXPECTED_FEATURES = 20_000
EXPECTED_JOBS = 4_392
EXPECTED_SBERT_DIMENSION = 384
SKILL_LABEL_OVERRIDES = {
    "aws": "AWS",
    "api": "API",
    "apis": "APIs",
    "cicd": "CI/CD",
    "etl": "ETL",
    "fastapi": "FastAPI",
    "graphql": "GraphQL",
    "llm": "LLM",
    "mlops": "MLOps",
    "nlp": "NLP",
    "rag": "RAG",
    "sql": "SQL",
}


class AnalyzeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cv_text: StrictStr
    jd_text: StrictStr | None = None
    explain: StrictBool = False


class ResumeChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: StrictStr
    cv_text: StrictStr
    jd_text: StrictStr = ""
    message: StrictStr


def _ensure_nltk_resources() -> None:
    resources = {
        "punkt": "tokenizers/punkt",
        "punkt_tab": "tokenizers/punkt_tab",
        "stopwords": "corpora/stopwords",
        "wordnet": "corpora/wordnet",
    }
    for package, resource_path in resources.items():
        try:
            nltk.data.find(resource_path)
        except LookupError:
            if not nltk.download(package, quiet=True):
                raise RuntimeError(f"Unable to download required NLTK resource: {package}")


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load runtime module: {path.name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ModelRuntime:
    def __init__(self) -> None:
        required_files = [
            "config.json",
            "manifest.json",
            "svm_selected.joblib",
            "tfidf_vectorizer.joblib",
            "jobs_val_tfidf.npz",
            "jobs_val_sbert.npy",
            "skills_lexicon.json",
            "lexicon_display.json",
            "sbert",
            "preprocess.py",
            "sbert_encode.py",
        ]
        missing = [name for name in required_files if not (ARTIFACTS / name).exists()]
        if missing:
            raise RuntimeError("Required runtime artifacts are missing")

        self.config = json.loads((ARTIFACTS / "config.json").read_text(encoding="utf-8"))
        self.manifest = json.loads((ARTIFACTS / "manifest.json").read_text(encoding="utf-8"))
        self.roles = self.config["roles"]
        self.temperature = float(self.config["temperature"])
        self.low_conf_threshold = float(self.config["low_conf_threshold"])
        self.chunk_words = int(self.config["sbert"]["chunk_words"])
        self.max_chunks = int(self.config["sbert"]["max_chunks"])
        self.model = joblib.load(ARTIFACTS / "svm_selected.joblib")
        self.vectorizer = joblib.load(ARTIFACTS / "tfidf_vectorizer.joblib")
        self.reference_tfidf = load_npz(ARTIFACTS / "jobs_val_tfidf.npz")
        self.reference_sbert = np.load(ARTIFACTS / "jobs_val_sbert.npy", mmap_mode="r")
        self.skills_lexicon = json.loads(
            (ARTIFACTS / "skills_lexicon.json").read_text(encoding="utf-8")
        )
        self.display_labels = json.loads(
            (ARTIFACTS / "lexicon_display.json").read_text(encoding="utf-8")
        )

        self._check_structure()
        _ensure_nltk_resources()
        self.preprocess = _load_module("deployment_preprocess", ARTIFACTS / "preprocess.py")

        import torch
        from sentence_transformers import SentenceTransformer

        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        self.sbert = SentenceTransformer(
            str(ARTIFACTS / "sbert"), local_files_only=True, device="cpu"
        )
        self.encode_docs = _load_module(
            "deployment_sbert_encode", ARTIFACTS / "sbert_encode.py"
        ).encode_docs
        self.preprocess.clean_and_normalize(
            "Software engineer with Python, database, and testing experience."
        )

    def _check_structure(self) -> None:
        if self.roles != self.manifest.get("class_order"):
            raise RuntimeError("Configured roles do not match manifest class order")
        if len(self.roles) != 10 or list(self.model.classes_) != list(range(len(self.roles))):
            raise RuntimeError("Model classes do not match configured role order")
        feature_count = len(self.vectorizer.vocabulary_)
        if feature_count != EXPECTED_FEATURES:
            raise RuntimeError("TF-IDF vectorizer feature count is invalid")
        if self.reference_tfidf.shape != (EXPECTED_JOBS, EXPECTED_FEATURES):
            raise RuntimeError("TF-IDF fit reference shape is invalid")
        if self.reference_sbert.shape != (EXPECTED_JOBS, EXPECTED_SBERT_DIMENSION):
            raise RuntimeError("SBERT fit reference shape is invalid")

    def clean(self, text: str) -> str:
        return self.preprocess.clean_and_normalize(text)

    def _skills(self, cv_clean: str, jd_clean: str) -> tuple[list[str], list[str]]:
        terms: list[str] = []
        for role_terms in self.skills_lexicon.values():
            for term in role_terms:
                if term not in terms:
                    terms.append(term)

        cv_padded = f" {cv_clean} "
        jd_padded = f" {jd_clean} "
        matched = [term for term in terms if f" {term} " in cv_padded and f" {term} " in jd_padded]
        missing = [term for term in terms if f" {term} " in jd_padded and f" {term} " not in cv_padded]

        def display_terms(selected: list[str]) -> list[str]:
            labels = [
                SKILL_LABEL_OVERRIDES.get(
                    term, self.display_labels.get(term, term.title())
                )
                for term in selected
            ]
            return list(dict.fromkeys(labels))[:10]

        return display_terms(matched), display_terms(missing)

    def _pair_similarity_batch(
        self, cvs_clean: list[str], jds_clean: list[str]
    ) -> list[dict[str, float]]:
        cv_tfidf = self.vectorizer.transform(cvs_clean)
        jd_tfidf = self.vectorizer.transform(jds_clean)
        cv_sbert = self.encode_docs(
            self.sbert, cvs_clean, self.chunk_words, self.max_chunks
        )
        jd_sbert = self.encode_docs(
            self.sbert, jds_clean, self.chunk_words, self.max_chunks
        )

        return [
            {
                "tfidf_cosine": float(tfidf_score),
                "sbert_cosine": float(sbert_score),
            }
            for tfidf_score, sbert_score in zip(
                np.asarray(cv_tfidf.multiply(jd_tfidf).sum(axis=1)).ravel(),
                np.sum(cv_sbert * jd_sbert, axis=1),
            )
        ]

    def analyze(self, cv_text: str, jd_text: str | None, explain: bool) -> dict[str, Any]:
        cv_clean = self.clean(cv_text)
        features = self.vectorizer.transform([cv_clean])
        probabilities = softmax(self.model.decision_function(features) / self.temperature, axis=1)[0]
        top_indices = np.argsort(-probabilities, kind="stable")[:3]
        prediction = int(top_indices[0])
        result: dict[str, Any] = {
            "roles": self.roles,
            "probabilities": {
                role: float(probabilities[index]) for index, role in enumerate(self.roles)
            },
            "top_three": [
                {"role": self.roles[index], "probability": float(probabilities[index])}
                for index in top_indices
            ],
            "low_confidence": bool(probabilities[prediction] < self.low_conf_threshold),
            "rationale_terms": None,
            "pair_similarity": None,
            "skills": None,
        }

        if explain:
            role_terms = self.skills_lexicon[self.roles[prediction]]
            cv_padded = f" {cv_clean} "
            rationale = [
                self.display_labels.get(term, term.title())
                for term in role_terms
                if f" {term} " in cv_padded
            ]
            result["rationale_terms"] = list(dict.fromkeys(rationale))[:5]

        if jd_text is not None:
            jd_clean = self.clean(jd_text)
            pair_similarity = self._pair_similarity_batch([cv_clean], [jd_clean])[0]
            matched, missing = self._skills(cv_clean, jd_clean)
            result["pair_similarity"] = pair_similarity
            result["skills"] = {"matched": matched, "missing": missing}

        return result


@asynccontextmanager
async def lifespan(application: FastAPI):
    application.state.runtime = None
    application.state.startup_error = None
    try:
        application.state.runtime = ModelRuntime()
    except Exception as error:
        application.state.startup_error = type(error).__name__
    yield
    application.state.runtime = None


app = FastAPI(title="Resume Role and Job Fit Analyzer", lifespan=lifespan)


@app.post("/api/resume/extract")
async def extract_resume(file: UploadFile = File(...)) -> dict[str, Any]:
    if not file.filename or Path(file.filename).suffix.lower() != ".pdf":
        raise HTTPException(status_code=422, detail="Choose a PDF file.")
    content = await file.read(MAX_PDF_BYTES + 1)
    if len(content) > MAX_PDF_BYTES:
        raise HTTPException(status_code=413, detail="PDF must be no larger than 10 MB.")
    if not content.startswith(b"%PDF-"):
        raise HTTPException(status_code=422, detail="This file does not appear to be a valid PDF.")
    try:
        from pypdf import PdfReader
        document = PdfReader(BytesIO(content), strict=False)
        if document.is_encrypted:
            raise HTTPException(status_code=422, detail="Upload an unlocked PDF.")
        if len(document.pages) > MAX_PDF_PAGES:
            raise HTTPException(status_code=422, detail="PDF must contain no more than 30 pages.")
        text = "\n".join(page.extract_text() or "" for page in document.pages).strip()
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=422, detail="Could not read this PDF.") from error
    if not text:
        raise HTTPException(status_code=422, detail="No selectable text was found in this PDF.")
    if len(text) > MAX_CHARACTERS:
        raise HTTPException(status_code=422, detail=f"Extracted resume text exceeds {MAX_CHARACTERS:,} characters.")
    return {"text": text}


@app.post("/api/resume/chat")
async def resume_chat(payload: ResumeChatRequest, request: Request) -> dict[str, Any]:
    if not payload.cv_text.strip() or len(payload.cv_text) > MAX_CHARACTERS:
        raise HTTPException(status_code=422, detail="Add resume text up to 15,000 characters.")
    if len(payload.jd_text) > MAX_CHARACTERS or not payload.message.strip() or len(payload.message) > 4000:
        raise HTTPException(status_code=422, detail="Job text or message is outside the allowed length.")
    runtime = getattr(request.app.state, "resume_agent", None)
    if runtime is None:
        try:
            from .resume_agent import ResumeAgentRuntime
            runtime = ResumeAgentRuntime()
            request.app.state.resume_agent = runtime
        except RuntimeError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        except Exception as error:
            raise HTTPException(status_code=503, detail="Google ADK is unavailable. Install project requirements and configure an API key.") from error
    try:
        return await runtime.chat(payload.session_id, payload.cv_text, payload.jd_text, payload.message)
    except Exception as error:
        diagnostic = str(error)
        for secret_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
            secret = os.getenv(secret_name)
            if secret:
                diagnostic = diagnostic.replace(secret, "[redacted]")
        LOGGER.error("Resume agent request failed (%s): %s", type(error).__name__, diagnostic[:600])
        if "resourceexhausted" in type(error).__name__.lower() or "429 RESOURCE_EXHAUSTED" in diagnostic:
            raise HTTPException(
                status_code=429,
                detail="Gemini’s free-tier request limit was reached. Wait about a minute, then retry. If it continues, check the active RPM, TPM, and daily limits in Google AI Studio. No PDF changes were applied.",
                headers={"Retry-After": "60"},
            ) from error
        raise HTTPException(status_code=502, detail="The agent request failed. Check the API key, model access, and quota, then retry.") from error


@app.post("/api/resume/apply-pdf-edits")
async def apply_pdf_edits(
    file: UploadFile = File(...),
    edits_json: str = Form(...),
) -> Response:
    if not file.filename or Path(file.filename).suffix.lower() != ".pdf":
        raise HTTPException(status_code=422, detail="Choose the original resume PDF.")
    content = await file.read(MAX_PDF_BYTES + 1)
    if len(content) > MAX_PDF_BYTES:
        raise HTTPException(status_code=413, detail="PDF must be no larger than 10 MB.")
    try:
        edits = json.loads(edits_json)
    except (TypeError, ValueError) as error:
        raise HTTPException(status_code=422, detail="The selected edit list is invalid.") from error
    if not isinstance(edits, list) or not 1 <= len(edits) <= 12:
        raise HTTPException(status_code=422, detail="Select between one and twelve resume edits.")
    cleaned_edits = []
    for item in edits:
        if not isinstance(item, dict):
            raise HTTPException(status_code=422, detail="The selected edit list is invalid.")
        before, after = item.get("before"), item.get("after")
        if not isinstance(before, str) or not isinstance(after, str) or not before.strip() or not after.strip():
            raise HTTPException(status_code=422, detail="Each selected edit needs source and replacement text.")
        if len(before) > 360 or len(after) > 360:
            raise HTTPException(status_code=422, detail="Keep each replacement under 360 characters.")
        cleaned_edits.append((before.strip(), after.strip()))
    try:
        import pymupdf
        pdf = pymupdf.open(stream=content, filetype="pdf")
        placements = []
        for before, after in cleaned_edits:
            matches = []
            for page_number, page in enumerate(pdf):
                for rect in page.search_for(before):
                    matches.append((page_number, rect))
            if len(matches) != 1:
                raise HTTPException(status_code=422, detail="A selected source phrase is missing or appears more than once. Review the PDF and try again.")
            page_number, rect = matches[0]
            page = pdf[page_number]
            spans = [span for block in page.get_text("dict")["blocks"] if "lines" in block
                     for line in block["lines"] for span in line["spans"]
                     if pymupdf.Rect(span["bbox"]).intersects(rect)]
            sample = spans[0] if spans else {"size": 9, "color": 0, "flags": 0}
            size = max(6.0, min(18.0, float(sample["size"])))
            is_bold = bool(sample["flags"] & 16)
            font = "hebo" if is_bold else "helv"
            color_value = int(sample["color"])
            color = ((color_value >> 16 & 255) / 255, (color_value >> 8 & 255) / 255, (color_value & 255) / 255)
            placements.append((page_number, rect, after, font, size, color))
            page.add_redact_annot(rect, fill=(1, 1, 1), cross_out=False)
        for page in pdf:
            page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE, graphics=pymupdf.PDF_REDACT_LINE_ART_NONE)
        for page_number, rect, after, font, size, color in placements:
            page = pdf[page_number]
            fit = -1
            current_size = size
            while fit < 0 and current_size >= 5.5:
                fit = page.insert_textbox(rect, after, fontname=font, fontsize=current_size,
                                          color=color, overlay=True)
                if fit < 0:
                    current_size -= 0.5
            if fit < 0:
                raise HTTPException(status_code=422, detail="A replacement does not fit its original line. Shorten the suggestion and retry.")
        result = pdf.tobytes(garbage=4, deflate=True)
        pdf.close()
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=422, detail="Could not safely apply these replacements to the PDF.") from error
    return Response(result, media_type="application/pdf",
                    headers={"Content-Disposition": 'attachment; filename="tailored-resume.pdf"'})


@app.exception_handler(RequestValidationError)
async def request_validation_error(_: Request, __: RequestValidationError) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": "Invalid request."})


def _runtime(request: Request) -> ModelRuntime:
    runtime = getattr(request.app.state, "runtime", None)
    if runtime is None:
        raise HTTPException(status_code=503, detail="Service is not ready.")
    return runtime


@app.get("/api/health")
def health(request: Request) -> JSONResponse:
    if getattr(request.app.state, "runtime", None) is None:
        return JSONResponse(status_code=503, content={"status": "not_ready"})
    return JSONResponse(status_code=200, content={"status": "ready"})


@app.get("/api/roles")
def roles(request: Request) -> dict[str, list[str]]:
    return {"roles": _runtime(request).roles}


def _validate_text(runtime: ModelRuntime, text: str, kind: str) -> str:
    if not text.strip():
        if kind == "JD":
            raise HTTPException(
                status_code=422,
                detail="Paste the full job description (at least 30 words).",
            )
        raise HTTPException(status_code=422, detail="Paste a CV with at least 20 words.")
    if len(text) > MAX_CHARACTERS:
        raise HTTPException(
            status_code=422,
            detail=f"{kind} must be no more than {MAX_CHARACTERS:,} characters.",
        )
    minimum_words = MIN_CV_WORDS if kind == "CV" else MIN_JD_WORDS
    if len(text.split()) < minimum_words:
        if kind == "JD":
            raise HTTPException(
                status_code=422,
                detail="Paste the full job description (at least 30 words).",
            )
        raise HTTPException(status_code=422, detail="CV must contain at least 20 words.")
    cleaned = runtime.clean(text)
    if len(cleaned.split()) < MIN_CLEAN_TOKENS:
        if kind == "JD":
            raise HTTPException(
                status_code=422,
                detail="Job description must contain enough usable text to analyze.",
            )
        raise HTTPException(
            status_code=422,
            detail="CV must contain enough English text to analyze.",
        )
    return cleaned


@app.post("/api/analyze")
def analyze(payload: AnalyzeRequest, request: Request) -> dict[str, Any]:
    runtime = _runtime(request)
    _validate_text(runtime, payload.cv_text, "CV")
    if payload.jd_text is not None:
        _validate_text(runtime, payload.jd_text, "JD")
    return runtime.analyze(payload.cv_text, payload.jd_text, payload.explain)


@app.post("/api/analyze-pdf")
async def analyze_pdf(
    request: Request,
    file: UploadFile = File(...),
    jd_text: str = Form(default=""),
    explain: bool = Form(default=False),
) -> dict[str, Any]:
    runtime = _runtime(request)
    if not file.filename or Path(file.filename).suffix.lower() != ".pdf":
        raise HTTPException(status_code=422, detail="Choose a PDF file to analyze.")
    content = await file.read(MAX_PDF_BYTES + 1)
    if len(content) > MAX_PDF_BYTES:
        raise HTTPException(status_code=413, detail="PDF must be no larger than 10 MB.")
    if not content.startswith(b"%PDF-"):
        raise HTTPException(status_code=422, detail="This file does not appear to be a valid PDF.")
    try:
        from pypdf import PdfReader

        document = PdfReader(BytesIO(content), strict=False)
        if document.is_encrypted:
            raise HTTPException(status_code=422, detail="This PDF is password protected. Upload an unlocked copy.")
        if len(document.pages) > MAX_PDF_PAGES:
            raise HTTPException(status_code=422, detail="PDF must contain no more than 30 pages.")
        cv_text = "\n".join(page.extract_text() or "" for page in document.pages)
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=422, detail="Could not read this PDF. Try exporting it again.") from error
    if not cv_text.strip():
        raise HTTPException(
            status_code=422,
            detail="No selectable text was found. This may be a scanned PDF; upload a text-based PDF or paste its text.",
        )
    _validate_text(runtime, cv_text, "CV")
    if jd_text.strip():
        _validate_text(runtime, jd_text, "JD")
    result = runtime.analyze(cv_text, jd_text if jd_text.strip() else None, explain)
    result["extracted_text"] = cv_text
    return result


app.mount("/", StaticFiles(directory=STATIC, html=True), name="ui")
