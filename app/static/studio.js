const STORE = "rolemark.resumeStudio.v2";
const PDFJS_URL = "https://cdnjs.cloudflare.com/ajax/libs/pdf.js/4.10.38/pdf.min.mjs";
let pdfjs;
try {
  pdfjs = await import(PDFJS_URL);
  pdfjs.GlobalWorkerOptions.workerSrc = "https://cdnjs.cloudflare.com/ajax/libs/pdf.js/4.10.38/pdf.worker.min.mjs";
} catch {
  pdfjs = null;
}

const fileInput = document.querySelector("#resume-file");
const drop = document.querySelector("#resume-drop");
const uploadMessage = document.querySelector("#upload-message");
const jobInput = document.querySelector("#job-text");
const chatInput = document.querySelector("#chat-input");
const chatLog = document.querySelector("#chat-log");
const chatForm = document.querySelector("#chat-form");
const sendButton = document.querySelector("#send-message");
const stateLabel = document.querySelector("#studio-state");
const viewer = document.querySelector("#pdf-pages");
const viewerEmpty = document.querySelector("#viewer-empty");
const viewerStatus = document.querySelector("#viewer-status");
const suggestionList = document.querySelector("#suggestion-list");
const quickPrompts = document.querySelector("#quick-prompts");
const applyButton = document.querySelector("#apply-edits");
const downloadButton = document.querySelector("#download-pdf");
let sessionId = "";
let sourceText = "";
let currentPdf = null;
let currentFileName = "resume.pdf";
let pdfDocument = null;
let pageLayers = [];
let turns = [];
let suggestions = [];
let loadingChat = false;
let zoomFactor = 1;

function persist() {
  try { localStorage.setItem(STORE, JSON.stringify({job:jobInput.value, turns, sessionId})); } catch { /* storage may be disabled */ }
}
function updateJobCount() {
  const n = jobInput.value.trim() ? jobInput.value.trim().split(/\s+/).length : 0;
  document.querySelector("#jd-count").textContent = n ? `${n} words` : "Optional";
  persist();
}
function setStatus(message, error = false) {
  stateLabel.textContent = message;
  stateLabel.style.color = error ? "var(--coral)" : "";
  document.querySelector(".studio-topbar .service-state").classList.toggle("working", /thinking|applying|loading/i.test(message));
  document.querySelector(".studio-topbar .service-state").classList.toggle("failed", error);
}
function escapeHtml(text) {
  return text.replace(/[&<>"']/g, char => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[char]));
}
function inlineMarkdown(text) {
  let safe = escapeHtml(text);
  safe = safe.replace(/`([^`]+)`/g, "<code>$1</code>");
  safe = safe.replace(/\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noreferrer">$1</a>');
  safe = safe.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>").replace(/__(.+?)__/g, "<strong>$1</strong>");
  safe = safe.replace(/\*(.+?)\*/g, "<em>$1</em>").replace(/_(.+?)_/g, "<em>$1</em>");
  return safe;
}
function markdownHtml(markdown) {
  const lines = markdown.replace(/\r/g, "").split("\n");
  const out = [];
  let paragraph = [], list = "", code = false, codeLines = [];
  const flushParagraph = () => { if (paragraph.length) { out.push(`<p>${paragraph.map(inlineMarkdown).join("<br>")}</p>`); paragraph = []; } };
  const closeList = () => { if (list) { out.push(`</${list}>`); list = ""; } };
  for (const line of lines) {
    if (/^\s*```/.test(line)) {
      flushParagraph(); closeList();
      if (code) { out.push(`<pre><code>${escapeHtml(codeLines.join("\n"))}</code></pre>`); codeLines = []; code = false; }
      else code = true;
      continue;
    }
    if (code) { codeLines.push(line); continue; }
    if (!line.trim()) { flushParagraph(); closeList(); continue; }
    const heading = line.match(/^\s*(#{1,3})\s+(.+)$/);
    if (heading) { flushParagraph(); closeList(); const level = heading[1].length; out.push(`<h${level}>${inlineMarkdown(heading[2])}</h${level}>`); continue; }
    const quote = line.match(/^\s*&gt;\s?(.*)$/) || line.match(/^\s*>\s?(.*)$/);
    if (quote) { flushParagraph(); closeList(); out.push(`<blockquote>${inlineMarkdown(quote[1])}</blockquote>`); continue; }
    const item = line.match(/^\s*(?:[-*+]\s+|\d+[.)]\s+)(.*)$/);
    if (item) {
      flushParagraph(); const nextList = /^\s*\d/.test(line) ? "ol" : "ul";
      if (list && list !== nextList) closeList();
      if (!list) { list = nextList; out.push(`<${list}>`); }
      out.push(`<li>${inlineMarkdown(item[1])}</li>`); continue;
    }
    closeList(); paragraph.push(line);
  }
  flushParagraph(); closeList();
  if (code) out.push(`<pre><code>${escapeHtml(codeLines.join("\n"))}</code></pre>`);
  return out.join("");
}
function addMessage(role, text, pending = false) {
  const row = document.createElement("article"); row.className = `chat-message ${role}${pending ? " pending" : ""}`;
  if (role === "assistant") { const icon = document.createElement("span"); icon.className = "assistant-mark"; icon.textContent = "R"; row.append(icon); }
  const body = document.createElement("div"); body.className = "message-body";
  if (role === "assistant" && !pending) body.innerHTML = markdownHtml(text);
  else body.textContent = text;
  row.append(body); chatLog.append(row); chatLog.scrollTop = chatLog.scrollHeight; return row;
}

function normalizedWithMap(items) {
  let text = ""; const itemRanges = [];
  items.forEach((item, itemIndex) => {
    if (itemIndex) text += " ";
    const start = text.length; text += item.str || "";
    itemRanges.push({start, end:text.length, itemIndex});
  });
  let normalized = "", map = [], inSpace = false;
  for (let i = 0; i < text.length; i++) {
    const space = /\s/.test(text[i]);
    if (space) {
      if (!normalized || inSpace) continue;
      normalized += " "; map.push(i); inSpace = true;
    } else { normalized += text[i].toLocaleLowerCase(); map.push(i); inSpace = false; }
  }
  return {text:normalized.trimEnd(), map, itemRanges};
}
function matchingItemIndices(pageLayer, phrase) {
  const {text, map, itemRanges} = pageLayer.search;
  const target = phrase.replace(/\s+/g, " ").trim().toLocaleLowerCase();
  if (!target) return [];
  const index = text.indexOf(target);
  if (index < 0) return [];
  const rawStart = map[index], rawEnd = map[index + target.length - 1] + 1;
  return itemRanges.filter(range => range.start < rawEnd && range.end > rawStart).map(range => range.itemIndex);
}
function setHighlights() {
  const located = new Set();
  for (const layer of pageLayers) {
    for (const span of layer.spans) { span.classList.remove("suggested", "active-edit"); span.dataset.edits = ""; }
  }
  for (const suggestion of suggestions) {
    suggestion.located = false;
    const phrase = suggestion.applied ? suggestion.after : suggestion.before;
    if (!suggestion.selected && !suggestion.applied) continue;
    for (const layer of pageLayers) {
      const indices = matchingItemIndices(layer, phrase);
      for (const index of indices) {
        suggestion.located = true;
        const span = layer.spans[index];
        located.add(suggestion.id);
        span.classList.add("suggested");
        if (suggestion.selected && !suggestion.applied) span.classList.add("active-edit");
        span.dataset.edits = `${span.dataset.edits} ${suggestion.id}`.trim();
      }
    }
  }
  const unlocated = suggestions.filter(item => (item.selected || item.applied) && !located.has(item.id));
  if (unlocated.length) viewerStatus.textContent = `${unlocated.length} selected suggestion${unlocated.length === 1 ? " could not" : "s could not"} be matched to visible PDF text. Review before applying.`;
  updateEditCount();
}
function scrollToSuggestion(suggestion) {
  const phrase = suggestion.applied ? suggestion.after : suggestion.before;
  for (const layer of pageLayers) {
    const indices = matchingItemIndices(layer, phrase);
    if (indices.length) { layer.pageNode.scrollIntoView({behavior:"smooth", block:"center"}); return; }
  }
  viewerStatus.textContent = "The phrase could not be located in the rendered PDF. Check its page or wording.";
}
async function loadPdf(blob) {
  if (!pdfjs) throw new Error("The PDF viewer could not load. Check your connection to cdnjs and reload this page.");
  currentPdf = blob;
  const bytes = new Uint8Array(await blob.arrayBuffer());
  pdfDocument = await pdfjs.getDocument({data:bytes}).promise;
  viewer.replaceChildren(); pageLayers = [];
  document.querySelector("#document-meta").textContent = `${pdfDocument.numPages} page${pdfDocument.numPages === 1 ? "" : "s"}`;
  viewerEmpty.hidden = true;
  const availableWidth = Math.max(300, viewer.clientWidth - 32);
  for (let number = 1; number <= pdfDocument.numPages; number++) {
    const page = await pdfDocument.getPage(number);
    const natural = page.getViewport({scale:1});
    const scale = Math.min(1.45, availableWidth / natural.width) * zoomFactor;
    const viewport = page.getViewport({scale});
    const pageNode = document.createElement("article"); pageNode.className = "pdf-page"; pageNode.dataset.page = number;
    pageNode.style.width = `${viewport.width}px`; pageNode.style.height = `${viewport.height}px`;
    const canvas = document.createElement("canvas"); const ratio = Math.min(window.devicePixelRatio || 1, 1.5);
    canvas.width = Math.floor(viewport.width * ratio); canvas.height = Math.floor(viewport.height * ratio);
    canvas.style.width = `${viewport.width}px`; canvas.style.height = `${viewport.height}px`;
    const context = canvas.getContext("2d", {alpha:false}); context.setTransform(ratio,0,0,ratio,0,0);
    await page.render({canvasContext:context, viewport}).promise;
    const textLayer = document.createElement("div"); textLayer.className = "pdf-text-layer";
    const content = await page.getTextContent(); const spans = [];
    for (const item of content.items) {
      if (!("str" in item)) continue;
      const tx = pdfjs.Util.transform(viewport.transform, item.transform);
      const span = document.createElement("span"); span.className = "text-fragment"; span.textContent = item.str;
      span.style.left = `${tx[4]}px`; span.style.top = `${tx[5] - Math.hypot(tx[2],tx[3])}px`;
      span.style.width = `${Math.max(1,item.width * scale)}px`; span.style.height = `${Math.max(1,Math.hypot(tx[2],tx[3]))}px`;
      span.style.fontSize = `${Math.max(1,Math.hypot(tx[2],tx[3]))}px`;
      span.dataset.index = spans.length; spans.push(span); textLayer.append(span);
    }
    const pageLabel = document.createElement("span"); pageLabel.className = "pdf-page-label"; pageLabel.textContent = `${number} / ${pdfDocument.numPages}`;
    pageNode.append(canvas, textLayer, pageLabel); viewer.append(pageNode);
    pageLayers.push({pageNumber:number, pageNode, spans, search:normalizedWithMap(content.items.filter(item => "str" in item))});
  }
  document.querySelector("#document-title").textContent = currentFileName;
  document.querySelector("#zoom-level").textContent = zoomFactor === 1 ? "Fit" : `${Math.round(zoomFactor * 100)}%`;
  setHighlights();
  if (!suggestions.length) viewerStatus.textContent = "Select a proposed edit in chat to locate and highlight its source text here.";
  setStatus("PDF ready"); downloadButton.disabled = false;
}
function renderSuggestions() {
  suggestionList.replaceChildren();
  for (const suggestion of suggestions) {
    const card = document.createElement("article"); card.className = `suggestion-card${suggestion.selected ? " selected" : ""}${suggestion.rejected ? " rejected" : ""}`;
    const head = document.createElement("div"); head.className = "suggestion-card-head";
    const actions = document.createElement("div"); actions.className = "suggestion-actions";
    const accept = document.createElement("button"); accept.type = "button"; accept.className = "suggestion-action accept"; accept.textContent = "✓"; accept.disabled = Boolean(suggestion.applied); accept.setAttribute("aria-label", "Accept suggestion"); accept.title = "Accept suggestion";
    accept.addEventListener("click", event => { event.stopPropagation(); suggestion.selected = true; suggestion.rejected = false; renderSuggestions(); setHighlights(); });
    const reject = document.createElement("button"); reject.type = "button"; reject.className = "suggestion-action reject"; reject.textContent = "×"; reject.disabled = Boolean(suggestion.applied); reject.setAttribute("aria-label", "Reject suggestion"); reject.title = "Reject suggestion";
    reject.addEventListener("click", event => { event.stopPropagation(); suggestion.selected = false; suggestion.rejected = true; renderSuggestions(); setHighlights(); });
    actions.append(accept, reject);
    const title = document.createElement("h3"); title.textContent = suggestion.applied ? "Applied to PDF · User approved" : suggestion.reason || "Suggested PDF edit";
    head.append(title, actions);
    const diff = document.createElement("p"); const before = document.createElement("del"); before.textContent = suggestion.before; const after = document.createElement("ins"); after.textContent = suggestion.after; diff.append(before, document.createTextNode(" → "), after);
    const reason = document.createElement("p"); reason.className = "suggestion-reason"; reason.textContent = suggestion.reason || "";
    card.append(head, diff, reason); card.addEventListener("click", event => { if (!event.target.closest("button")) scrollToSuggestion(suggestion); });
    suggestionList.append(card);
  }
  updateEditCount();
}
function updateEditCount() {
  const selected = suggestions.filter(item => item.selected && !item.applied && item.located).length;
  const unlocated = suggestions.filter(item => item.selected && !item.applied && !item.located).length;
  applyButton.disabled = !currentPdf || selected === 0;
  const badge = document.querySelector("#edit-count"); badge.hidden = !suggestions.length;
  badge.textContent = `${selected} selected${unlocated ? ` · ${unlocated} not found` : ""}`;
  if (selected) viewerStatus.textContent = `${selected} proposed passage${selected === 1 ? "" : "s"} highlighted. Uncheck any edit you don’t want to apply.`;
}
function showSuggestions(items) {
  const existing = new Set(suggestions.map(item => `${item.before}\u0000${item.after}`));
  for (const item of items) {
    if (typeof item.before !== "string" || typeof item.after !== "string" || existing.has(`${item.before}\u0000${item.after}`)) continue;
    suggestions.push({...item, id:crypto.randomUUID ? crypto.randomUUID() : String(Math.random()), selected:false, rejected:false, applied:false});
    existing.add(`${item.before}\u0000${item.after}`);
  }
  renderSuggestions(); setHighlights();
}

function restoreChat() {
  try {
    const saved = JSON.parse(localStorage.getItem(STORE) || "{}");
    jobInput.value = saved.job || ""; turns = Array.isArray(saved.turns) ? saved.turns.slice(-40) : [];
    sessionId = saved.sessionId || (crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}-${Math.random()}`);
    if (turns.length) { chatLog.replaceChildren(); turns.forEach(turn => addMessage(turn.role, turn.text)); }
    quickPrompts.hidden = turns.length > 0;
  } catch { sessionId = crypto.randomUUID ? crypto.randomUUID() : String(Date.now()); }
  updateJobCount();
}
restoreChat();

drop.addEventListener("dragover", event => { event.preventDefault(); drop.classList.add("dragging"); });
drop.addEventListener("dragleave", () => drop.classList.remove("dragging"));
drop.addEventListener("drop", event => {
  event.preventDefault(); drop.classList.remove("dragging");
  const pdf = event.dataTransfer.files[0]; if (!pdf) return;
  const transfer = new DataTransfer(); transfer.items.add(pdf); fileInput.files = transfer.files; fileInput.dispatchEvent(new Event("change"));
});
fileInput.addEventListener("change", async () => {
  const file = fileInput.files[0]; if (!file) return;
  if (!file.name.toLowerCase().endsWith(".pdf") || file.size > 10 * 1024 * 1024) {
    uploadMessage.textContent = "Choose a PDF no larger than 10 MB."; return;
  }
  currentFileName = file.name; currentPdf = file; sourceText = ""; suggestions = []; renderSuggestions();
  document.querySelector("#file-name").textContent = file.name; document.querySelector("#file-state").textContent = "Loading PDF and extracting text…";
  uploadMessage.textContent = ""; setStatus("Loading PDF…");
  try {
    const body = new FormData(); body.append("file", file);
    const response = await fetch("/api/resume/extract", {method:"POST", body}); const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Could not read this PDF.");
    sourceText = data.text;
    await loadPdf(file);
    document.querySelector("#file-state").textContent = `${pdfDocument.numPages} page${pdfDocument.numPages === 1 ? "" : "s"} · ready`;
    viewerStatus.textContent = "PDF ready. Ask the editor to review or flag specific text.";
  } catch (error) {
    uploadMessage.textContent = error.message; setStatus("PDF could not be loaded", true); viewerEmpty.hidden = false;
  }
  fileInput.value = "";
});
jobInput.addEventListener("input", updateJobCount);

async function sendChat(sent, userRow = null, isRetry = false) {
  if (loadingChat) return;
  if (!isRetry) {
    turns.push({role:"user", text:sent});
    userRow = addMessage("user", sent);
    quickPrompts.hidden = true;
  }
  const pending = addMessage("assistant", "Thinking…", true);
  loadingChat = true; sendButton.disabled = true; setStatus("Thinking…"); persist();
  let response = null;
  try {
    response = await fetch("/api/resume/chat", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({session_id:sessionId, cv_text:sourceText, jd_text:jobInput.value, message:sent})});
    const data = await response.json(); if (!response.ok) throw new Error(data.detail || "The request failed.");
    pending.remove(); addMessage("assistant", data.reply); turns.push({role:"assistant", text:data.reply});
    if (Array.isArray(data.suggestions) && data.suggestions.length) showSuggestions(data.suggestions);
    persist(); setStatus("Ready");
  } catch (error) {
    pending.remove();
    const quotaError = response?.status === 429;
    const errorRow = addMessage("assistant", error.message);
    if (quotaError) {
      const retry = document.createElement("button"); retry.className = "retry-button"; retry.type = "button";
      let seconds = Number(response.headers.get("Retry-After")) || 60;
      retry.disabled = true;
      const updateRetry = () => { retry.textContent = seconds > 0 ? `Retry in ${seconds}s` : "Retry now"; retry.disabled = seconds > 0; };
      updateRetry();
      const timer = setInterval(() => { seconds -= 1; updateRetry(); if (seconds <= 0) clearInterval(timer); }, 1000);
      retry.addEventListener("click", () => { clearInterval(timer); errorRow.remove(); userRow?.remove(); turns.pop(); persist(); sendChat(sent, null, false); });
      errorRow.querySelector(".message-body").append(retry);
      setStatus("Gemini rate limit · retry available shortly", true);
    } else {
      turns.push({role:"assistant", text:error.message}); setStatus("Request failed", true);
    }
    persist();
  } finally { loadingChat = false; sendButton.disabled = false; chatInput.focus(); }
}

chatForm.addEventListener("submit", async event => {
  event.preventDefault(); if (loadingChat) return;
  const message = chatInput.value.trim(); if (!message) return;
  if (!sourceText || !currentPdf) { addMessage("assistant", "Upload your resume PDF first so I can refer to actual text and highlight proposed edits in its pages."); return; }
  const sent = message; chatInput.value = ""; await sendChat(sent);
});

applyButton.addEventListener("click", async () => {
  const selected = suggestions.filter(item => item.selected && !item.applied);
  if (!currentPdf || !selected.length) return;
  applyButton.disabled = true; setStatus("Applying selected changes…"); viewerStatus.textContent = "Writing replacements into the PDF. This can take a moment.";
  try {
    const body = new FormData(); body.append("file", currentPdf, currentFileName);
    body.append("edits_json", JSON.stringify(selected.map(({before,after}) => ({before,after}))));
    const response = await fetch("/api/resume/apply-pdf-edits", {method:"POST", body});
    if (!response.ok) { const error = await response.json(); throw new Error(error.detail || "The selected edits could not be applied."); }
    const updated = await response.blob();
    for (const item of selected) { sourceText = sourceText.replace(item.before, item.after); item.applied = true; item.selected = false; }
    currentPdf = new File([updated], currentFileName, {type:"application/pdf"});
    await loadPdf(currentPdf); renderSuggestions();
    viewerStatus.textContent = "Selected changes are applied. The updated PDF is ready to download.";
    setStatus("Changes applied");
  } catch (error) { viewerStatus.textContent = error.message; setStatus("Could not apply changes", true); updateEditCount(); }
});
downloadButton.addEventListener("click", () => {
  if (!currentPdf) return;
  const url = URL.createObjectURL(currentPdf); const link = document.createElement("a");
  link.href = url; link.download = `tailored-${currentFileName}`; link.click(); setTimeout(() => URL.revokeObjectURL(url), 1500);
});
document.querySelector("#clear-chat").addEventListener("click", () => {
  turns = []; sessionId = crypto.randomUUID ? crypto.randomUUID() : String(Date.now());
  chatLog.replaceChildren(); addMessage("assistant", "Chat cleared. Your PDF and job description are still here. Ask me what to review or which text to flag."); quickPrompts.hidden = false; persist();
});
quickPrompts.addEventListener("click", event => {
  const prompt = event.target.closest("[data-prompt]")?.dataset.prompt;
  if (!prompt) return;
  chatInput.value = prompt; chatForm.requestSubmit();
});
window.addEventListener("resize", () => {
  if (!currentPdf) return;
  clearTimeout(window.__rolemarkResizeTimer);
  window.__rolemarkResizeTimer = setTimeout(() => loadPdf(currentPdf).catch(error => { viewerStatus.textContent = error.message; }), 180);
});

for (const [selector, delta] of [["#zoom-in", .15], ["#zoom-out", -.15]]) {
  document.querySelector(selector).addEventListener("click", () => {
    if (!currentPdf) return;
    zoomFactor = Math.max(.65, Math.min(2.4, Math.round((zoomFactor + delta) * 100) / 100));
    loadPdf(currentPdf).catch(error => { viewerStatus.textContent = error.message; });
  });
}
document.querySelector("#zoom-level").addEventListener("click", () => {
  if (!currentPdf) return;
  zoomFactor = 1; loadPdf(currentPdf).catch(error => { viewerStatus.textContent = error.message; });
});
window.addEventListener("wheel", event => {
  if (event.ctrlKey || !event.deltaY) return;
  const region = event.target.closest?.(".pdf-pages,.chat-log,.suggestion-list,.editor-sidebar,#job-text");
  if (!region) return;
  if (region.scrollHeight > region.clientHeight + 1) {
    const multiplier = event.deltaMode === 1 ? 32 : event.deltaMode === 2 ? region.clientHeight : 1;
    event.preventDefault(); region.scrollTop += event.deltaY * multiplier;
  }
}, {passive:false});
