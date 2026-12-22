const form = document.querySelector("#analyze-form");
const cvInput = document.querySelector("#cv-text");
const jdInput = document.querySelector("#jd-text");
const pdfInput = document.querySelector("#cv-pdf");
const pdfDrop = document.querySelector(".pdf-drop");
const pdfFeedback = document.querySelector("#pdf-feedback");
const cvCount = document.querySelector("#cv-count");
const jdCount = document.querySelector("#jd-count");
const cvFeedback = document.querySelector("#cv-feedback");
const jdFeedback = document.querySelector("#jd-feedback");
const analyzeButton = document.querySelector("#analyze-button");
const clearButton = document.querySelector("#clear-button");
const newAnalysisButton = document.querySelector("#new-analysis");
const resultState = document.querySelector("#result-state");
const resultError = document.querySelector("#result-error");
const resultEmpty = document.querySelector("#result-empty");
const resultContent = document.querySelector("#result-content");
const serviceStatus = document.querySelector("#service-status");
const serviceState = serviceStatus.parentElement;

function wordCount(value) {
  const trimmed = value.trim();
  return trimmed ? trimmed.split(/\s+/).length : 0;
}

function updateCount(input, output) {
  const count = wordCount(input.value);
  output.textContent = `${count} ${count === 1 ? "word" : "words"}`;
}

function setLoading(loading) {
  analyzeButton.disabled = loading;
  analyzeButton.querySelector("span:first-child").textContent = loading ? "Analyzing…" : "Analyze resume";
  resultState.textContent = loading ? "Analyzing" : "Ready";
  resultState.className = loading ? "result-state loading" : "result-state";
}

function showError(message) {
  resultError.textContent = message;
  resultError.hidden = false;
  resultEmpty.hidden = true;
  resultContent.hidden = true;
  resultState.textContent = "Needs attention";
  resultState.className = "result-state";
}

function renderTerms(container, terms) {
  container.replaceChildren();
  if (!Array.isArray(terms) || terms.length === 0) {
    const empty = document.createElement("li");
    empty.className = "skill-empty";
    empty.textContent = "None identified";
    container.append(empty);
    return 0;
  }
  let count = 0;
  for (const term of terms) {
    if (typeof term !== "string") continue;
    const item = document.createElement("li");
    item.textContent = term;
    container.append(item);
    count += 1;
  }
  return count;
}

function displayResult(data) {
  if (!data || !Array.isArray(data.top_three) || data.top_three.length !== 3 || !data.probabilities) {
    throw new Error("The service returned an unexpected response. Please try again.");
  }
  const extractedTextPanel = document.querySelector("#extracted-text-panel");
  extractedTextPanel.hidden = typeof data.extracted_text !== "string";
  extractedTextPanel.open = false;
  document.querySelector("#extracted-text").textContent =
    typeof data.extracted_text === "string" ? data.extracted_text : "";
  const roleList = document.querySelector("#role-list");
  roleList.replaceChildren();
  for (const [index, item] of data.top_three.entries()) {
    if (typeof item.role !== "string" || typeof item.probability !== "number") {
      throw new Error("The service returned an unexpected response. Please try again.");
    }
    const row = document.createElement("div");
    row.className = "role-row";
    const rank = document.createElement("span");
    rank.className = "role-rank";
    rank.textContent = `0${index + 1}`;
    const body = document.createElement("div");
    const role = document.createElement("div");
    role.className = "role-name";
    role.textContent = item.role;
    const track = document.createElement("div");
    track.className = "role-track";
    const fill = document.createElement("div");
    fill.className = "role-fill";
    fill.style.setProperty("--fill-width", `${Math.max(0, Math.min(100, item.probability * 100))}%`);
    track.append(fill);
    body.append(role, track);
    const score = document.createElement("span");
    score.className = "role-score";
    score.textContent = `~${Math.round(item.probability * 100)}%`;
    row.append(rank, body, score);
    roleList.append(row);
  }

  const allRolesList = document.querySelector("#all-roles-list");
  allRolesList.replaceChildren();
  const orderedRoles = Array.isArray(data.roles) ? data.roles : Object.keys(data.probabilities);
  for (const roleName of orderedRoles) {
    const probability = data.probabilities[roleName];
    if (typeof roleName !== "string" || typeof probability !== "number") continue;
    const row = document.createElement("div");
    row.className = "all-role-row";
    const name = document.createElement("span");
    name.textContent = roleName;
    const score = document.createElement("strong");
    score.textContent = `~${Math.round(probability * 100)}%`;
    row.append(name, score);
    allRolesList.append(row);
  }

  const confidenceNote = document.querySelector("#confidence-note");
  confidenceNote.hidden = !data.low_confidence;
  confidenceNote.textContent = data.low_confidence
    ? "The highest role score is below the validated confidence threshold. Treat this ranking with extra care."
    : "";

  const similarityPanel = document.querySelector("#similarity-panel");
  similarityPanel.hidden = !data.pair_similarity;
  if (data.pair_similarity) {
    const { tfidf_cosine: tfidfCosine, sbert_cosine: sbertCosine } = data.pair_similarity;
    if (typeof tfidfCosine !== "number" || typeof sbertCosine !== "number") {
      throw new Error("The service returned unexpected similarity signals. Please try again.");
    }
    document.querySelector("#tfidf-cosine").textContent = tfidfCosine.toFixed(3);
    document.querySelector("#sbert-cosine").textContent = sbertCosine.toFixed(3);
  }

  const skillsPanel = document.querySelector("#skills-panel");
  skillsPanel.hidden = !data.skills;
  if (data.skills) {
    const matchedCount = renderTerms(document.querySelector("#matched-skills"), data.skills.matched);
    const missingCount = renderTerms(document.querySelector("#missing-skills"), data.skills.missing);
    document.querySelector("#matched-count").textContent = matchedCount;
    document.querySelector("#missing-count").textContent = missingCount;
    document.querySelector("#skills-summary").textContent = `${matchedCount} matched · ${missingCount} not found`;
  }

  const keySignalsPanel = document.querySelector("#key-signals-panel");
  keySignalsPanel.hidden = data.rationale_terms === null || !Array.isArray(data.rationale_terms);
  if (!keySignalsPanel.hidden) {
    document.querySelector("#rationale-terms").textContent = data.rationale_terms.length
      ? data.rationale_terms.join(", ")
      : "No key terms identified for the leading role match.";
  }

  resultError.hidden = true;
  resultEmpty.hidden = true;
  resultContent.hidden = false;
  resultState.textContent = "Analysis complete";
  resultState.className = "result-state complete";
}

async function checkService() {
  try {
    const response = await fetch("/api/health");
    const data = await response.json();
    if (response.ok && data.status === "ready") {
      serviceStatus.textContent = "Ready";
      serviceState.classList.add("ready");
    } else {
      serviceStatus.textContent = "Loading model";
    }
  } catch {
    serviceStatus.textContent = "Service unavailable";
  }
}

cvInput.addEventListener("input", () => {
  if (cvInput.value && pdfInput.files.length) {
    pdfInput.value = "";
    document.querySelector("#pdf-prompt").textContent = "Choose a PDF";
    document.querySelector("#pdf-status").textContent = "or drop it here";
  }
  updateCount(cvInput, cvCount);
  cvFeedback.textContent = cvInput.value.length > 15000 ? "Maximum 15,000 characters." : "";
});
jdInput.addEventListener("input", () => {
  updateCount(jdInput, jdCount);
  jdFeedback.textContent = jdInput.value.length > 15000 ? "Maximum 15,000 characters." : "";
});

function selectPdf(file) {
  pdfFeedback.textContent = "";
  if (!file) return;
  if (!file.name.toLowerCase().endsWith(".pdf") || file.type && file.type !== "application/pdf") {
    pdfInput.value = "";
    pdfFeedback.textContent = "Choose a PDF file.";
    return;
  }
  if (file.size > 10 * 1024 * 1024) {
    pdfInput.value = "";
    pdfFeedback.textContent = "PDF must be no larger than 10 MB.";
    return;
  }
  document.querySelector("#pdf-prompt").textContent = file.name;
  document.querySelector("#pdf-status").textContent = "Ready to analyze · click to replace";
  cvInput.value = "";
  updateCount(cvInput, cvCount);
  cvFeedback.textContent = "";
}

pdfInput.addEventListener("change", () => selectPdf(pdfInput.files[0]));
for (const name of ["dragenter", "dragover"]) {
  pdfDrop.addEventListener(name, (event) => { event.preventDefault(); pdfDrop.classList.add("dragging"); });
}
for (const name of ["dragleave", "drop"]) {
  pdfDrop.addEventListener(name, (event) => { event.preventDefault(); pdfDrop.classList.remove("dragging"); });
}
pdfDrop.addEventListener("drop", (event) => {
  const file = event.dataTransfer.files[0];
  if (!file) return;
  const transfer = new DataTransfer();
  transfer.items.add(file);
  pdfInput.files = transfer.files;
  selectPdf(file);
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  cvFeedback.textContent = "";
  jdFeedback.textContent = "";
  const cvWords = wordCount(cvInput.value);
  const jdWords = wordCount(jdInput.value);
  const pdfFile = pdfInput.files[0];
  if (!pdfFile && (!cvInput.value.trim() || cvWords < 20)) {
    cvFeedback.textContent = "Enter a CV with at least 20 words.";
    cvInput.focus();
    return;
  }
  if (!pdfFile && cvInput.value.length > 15000) {
    cvFeedback.textContent = "Maximum 15,000 characters.";
    cvInput.focus();
    return;
  }
  if (jdInput.value.trim() && (jdWords < 30 || jdInput.value.length > 15000)) {
    jdFeedback.textContent = jdInput.value.length > 15000
      ? "Maximum 15,000 characters."
      : "Paste the full job description (at least 30 words).";
    jdInput.focus();
    return;
  }

  setLoading(true);
  resultError.hidden = true;
  resultEmpty.hidden = true;
  resultContent.hidden = true;
  try {
    let response;
    if (pdfFile) {
      const body = new FormData();
      body.append("file", pdfFile);
      body.append("jd_text", jdInput.value);
      body.append("explain", document.querySelector("#explain").checked);
      response = await fetch("/api/analyze-pdf", { method: "POST", body });
    } else {
      response = await fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          cv_text: cvInput.value,
          ...(jdInput.value.trim() ? { jd_text: jdInput.value } : {}),
          explain: document.querySelector("#explain").checked,
        }),
      });
    }
    const data = await response.json();
    if (!response.ok) {
      throw new Error(typeof data.detail === "string" ? data.detail : "Analysis failed. Check the text and try again.");
    }
    displayResult(data);
  } catch (error) {
    showError(error instanceof Error ? error.message : "Unable to complete analysis. Please try again.");
  } finally {
    analyzeButton.disabled = false;
    analyzeButton.querySelector("span:first-child").textContent = "Analyze resume";
  }
});

updateCount(cvInput, cvCount);
updateCount(jdInput, jdCount);
checkService();

function resetAnalysis() {
  form.reset();
  document.querySelector("#pdf-prompt").textContent = "Choose a PDF";
  document.querySelector("#pdf-status").textContent = "or drop it here";
  pdfFeedback.textContent = "";
  updateCount(cvInput, cvCount);
  updateCount(jdInput, jdCount);
  cvFeedback.textContent = "";
  jdFeedback.textContent = "";
  resultError.hidden = true;
  resultContent.hidden = true;
  resultEmpty.hidden = false;
  document.querySelector("#all-roles-panel").open = false;
  resultState.textContent = "Ready";
  resultState.className = "result-state";
  cvInput.focus();
}

clearButton.addEventListener("click", resetAnalysis);
newAnalysisButton.addEventListener("click", resetAnalysis);
