const API_BASE = window.location.protocol.startsWith("http")
  ? window.location.origin
  : "http://127.0.0.1:5000";

const fileAInput = document.getElementById("fileA");
const fileBInput = document.getElementById("fileB");
const fileAName = document.getElementById("fileAName");
const fileBName = document.getElementById("fileBName");
const pickAButton = document.getElementById("pickA");
const pickBButton = document.getElementById("pickB");
const dropA = document.getElementById("dropA");
const dropB = document.getElementById("dropB");
const analyzeBtn = document.getElementById("analyzeBtn");
const compareBtn = document.getElementById("compareBtn");
const statusBox = document.getElementById("statusBox");
const progressWrap = document.getElementById("progressWrap");
const progressBar = document.getElementById("progressBar");
const progressText = document.getElementById("progressText");
const resultsSection = document.getElementById("results");
const exportPdfBtn = document.getElementById("exportPdf");

const plagiarismValue = document.getElementById("plagiarismValue");
const aiValue = document.getElementById("aiValue");
const humanValue = document.getElementById("humanValue");
const exactValue = document.getElementById("exactValue");
const paraphrasedValue = document.getElementById("paraphrasedValue");
const highlightedList = document.getElementById("highlightedList");
const sourcesList = document.getElementById("sourcesList");

const aiChartCanvas = document.getElementById("aiChart");
const plagiarismChartCanvas = document.getElementById("plagiarismChart");

let selectedFileA = null;
let selectedFileB = null;
let aiChart = null;
let plagiarismChart = null;
let latestAnalysisId = "";

function showStatus(message, type = "info") {
  statusBox.className = `status ${type}`;
  statusBox.textContent = message;
  statusBox.classList.remove("hidden");
}

function hideStatus() {
  statusBox.classList.add("hidden");
  statusBox.textContent = "";
}

function setButtonsDisabled(disabled) {
  analyzeBtn.disabled = disabled;
  compareBtn.disabled = disabled;
  if (latestAnalysisId) {
    exportPdfBtn.disabled = disabled;
  }
}

function setProgress(percent) {
  const clamped = Math.max(0, Math.min(100, Math.round(percent)));
  progressWrap.classList.remove("hidden");
  progressBar.style.width = `${clamped}%`;
  progressText.textContent = `${clamped}%`;
}

function hideProgress() {
  progressWrap.classList.add("hidden");
  progressBar.style.width = "0%";
  progressText.textContent = "0%";
}

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function safeUrl(url) {
  try {
    const parsed = new URL(String(url || ""), window.location.origin);
    if (parsed.protocol === "http:" || parsed.protocol === "https:") {
      return parsed.href;
    }
  } catch (error) {
    // Ignore invalid URL.
  }
  return "#";
}

function createEntry(content, cls = "different", meta = "") {
  const node = document.createElement("article");
  node.className = `entry ${cls}`;
  node.innerHTML = `<p>${content}</p>${meta ? `<small>${meta}</small>` : ""}`;
  return node;
}

function bindDropzone({ input, zone, picker, nameLabel, setter }) {
  picker.addEventListener("click", () => input.click());

  input.addEventListener("change", () => {
    const file = input.files && input.files[0] ? input.files[0] : null;
    setter(file);
    nameLabel.textContent = file ? file.name : "No file selected";
  });

  ["dragenter", "dragover"].forEach((eventName) => {
    zone.addEventListener(eventName, (event) => {
      event.preventDefault();
      zone.classList.add("active");
    });
  });
  ["dragleave", "drop"].forEach((eventName) => {
    zone.addEventListener(eventName, (event) => {
      event.preventDefault();
      zone.classList.remove("active");
    });
  });

  zone.addEventListener("drop", (event) => {
    const [file] = event.dataTransfer.files;
    if (!file) {
      return;
    }
    setter(file);
    nameLabel.textContent = file.name;
  });
}

function postFormWithProgress(endpoint, formData) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${API_BASE}${endpoint}`);

    xhr.upload.addEventListener("progress", (event) => {
      if (!event.lengthComputable) {
        return;
      }
      const percent = (event.loaded / event.total) * 100;
      setProgress(percent);
    });

    xhr.onreadystatechange = () => {
      if (xhr.readyState !== XMLHttpRequest.DONE) {
        return;
      }
      setProgress(100);
      const raw = xhr.responseText || "";
      let payload = {};
      try {
        payload = raw ? JSON.parse(raw) : {};
      } catch (error) {
        payload = {};
      }

      if (xhr.status < 200 || xhr.status >= 300) {
        const message = payload.error && payload.error.message
          ? payload.error.message
          : `Request failed (${xhr.status}).`;
        reject(new Error(message));
        return;
      }
      resolve(payload);
    };

    xhr.onerror = () => reject(new Error("Network request failed."));
    xhr.send(formData);
  });
}

function renderAiChart(aiProbability, humanProbability) {
  if (aiChart) {
    aiChart.destroy();
  }
  aiChart = new Chart(aiChartCanvas, {
    type: "doughnut",
    data: {
      labels: ["AI Probability", "Human Probability"],
      datasets: [
        {
          data: [aiProbability, humanProbability],
          backgroundColor: ["#1d6ed8", "#1c9d73"],
          borderWidth: 0,
        },
      ],
    },
    options: {
      responsive: true,
      plugins: {
        legend: { position: "bottom" },
      },
    },
  });
}

function renderPlagiarismChart(plagiarismPercentage) {
  if (plagiarismChart) {
    plagiarismChart.destroy();
  }
  plagiarismChart = new Chart(plagiarismChartCanvas, {
    type: "bar",
    data: {
      labels: ["Plagiarism Score"],
      datasets: [
        {
          label: "Percentage",
          data: [plagiarismPercentage],
          backgroundColor: ["#e57f2d"],
          borderRadius: 8,
        },
      ],
    },
    options: {
      responsive: true,
      scales: {
        y: {
          beginAtZero: true,
          max: 100,
          ticks: {
            callback: (value) => `${value}%`,
          },
        },
      },
      plugins: {
        legend: { display: false },
      },
    },
  });
}

function renderHighlights(highlights) {
  highlightedList.innerHTML = "";
  if (!highlights || highlights.length === 0) {
    highlightedList.appendChild(createEntry("No sentence-level matches found.", "different"));
    return;
  }

  highlights.forEach((item) => {
    const sentence = escapeHtml(item.sentence || "");
    const label = item.label || "different";
    const similarity = Number(item.similarity || 0).toFixed(4);
    const source = item.source || item.source_text || "";
    const sourceText = source ? `Source: ${escapeHtml(source)}` : "No matched source";
    const sourceUrl = item.source_url ? ` | <a href="${safeUrl(item.source_url)}" target="_blank" rel="noopener noreferrer">Open source</a>` : "";
    highlightedList.appendChild(
      createEntry(
        sentence,
        ["exact", "paraphrased", "different"].includes(label) ? label : "different",
        `Similarity: ${similarity} | ${sourceText}${sourceUrl}`
      )
    );
  });
}

function renderSources(data) {
  sourcesList.innerHTML = "";

  if (data.internet_check && data.internet_check.message) {
    const status = data.internet_check.status === "error" ? "warning" : "info";
    showStatus(data.internet_check.message, status);
  }

  const docMatches = data.document_matches || [];
  const internetMatches = data.internet_matches || [];

  if (docMatches.length === 0 && internetMatches.length === 0) {
    sourcesList.appendChild(createEntry("No external or historical sources detected.", "different"));
    return;
  }

  docMatches.forEach((item) => {
    sourcesList.appendChild(
      createEntry(
        `<strong>Previous Document:</strong> ${escapeHtml(item.filename || "Unknown")}`,
        "source",
        `Similarity: ${Number(item.similarity_score || 0).toFixed(2)}% | Matched sentences: ${item.match_count || 0}`
      )
    );
  });

  internetMatches.forEach((item) => {
    const url = safeUrl(item.source_url || "");
    const sourceLabel = item.assignment ? `${item.assignment} - ` : "";
    sourcesList.appendChild(
      createEntry(
        `<strong>${escapeHtml(sourceLabel + (item.title || "Web source"))}:</strong> <a href="${url}" target="_blank" rel="noopener noreferrer">${escapeHtml(url)}</a>`,
        "source",
        `Similarity: ${Number(item.similarity || 0).toFixed(4)}`
      )
    );
  });
}

function updateExportButton(analysisId) {
  latestAnalysisId = analysisId || "";
  if (!latestAnalysisId) {
    exportPdfBtn.classList.add("hidden");
    return;
  }
  exportPdfBtn.classList.remove("hidden");
}

function renderResults(envelope, mode) {
  const data = envelope.data || {};
  const summary = data.summary || {};
  const aiDetection = data.ai_detection || {};

  const plagiarism = Number(
    summary.assignment_similarity ?? summary.plagiarism_percentage ?? 0
  ).toFixed(2);

  const aiProbability = Number(
    mode === "compare"
      ? aiDetection.average_ai_probability || 0
      : aiDetection.ai_probability || 0
  ).toFixed(2);
  const humanProbability = Number(100 - Number(aiProbability)).toFixed(2);

  plagiarismValue.textContent = `${plagiarism}%`;
  aiValue.textContent = `${aiProbability}%`;
  humanValue.textContent = `${humanProbability}%`;
  exactValue.textContent = String(summary.exact_match_count ?? 0);
  paraphrasedValue.textContent = String(summary.paraphrased_match_count ?? 0);

  renderAiChart(Number(aiProbability), Number(humanProbability));
  renderPlagiarismChart(Number(plagiarism));

  renderHighlights(data.highlighted_sentences || []);
  renderSources(data);
  updateExportButton(data.analysis_id || "");

  resultsSection.classList.remove("hidden");
}

async function exportReportPdf() {
  if (!latestAnalysisId) {
    showStatus("Run analysis first to enable PDF export.", "warning");
    return;
  }

  try {
    setButtonsDisabled(true);
    showStatus("Generating PDF report...", "info");
    const response = await fetch(`${API_BASE}/export-pdf`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ analysis_id: latestAnalysisId }),
    });

    if (!response.ok) {
      let message = `PDF export failed (${response.status}).`;
      try {
        const payload = await response.json();
        if (payload.error && payload.error.message) {
          message = payload.error.message;
        }
      } catch (error) {
        // Keep fallback message.
      }
      throw new Error(message);
    }

    const blob = await response.blob();
    const disposition = response.headers.get("Content-Disposition") || "";
    const fileMatch = disposition.match(/filename=\"?([^\";]+)\"?/i);
    const fileName = fileMatch && fileMatch[1] ? fileMatch[1] : "plagiarism_report.pdf";

    const url = window.URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = fileName;
    document.body.appendChild(link);
    link.click();
    link.remove();
    window.URL.revokeObjectURL(url);
    showStatus("PDF report downloaded.", "success");
  } catch (error) {
    showStatus(error.message, "error");
  } finally {
    setButtonsDisabled(false);
  }
}

async function runAnalyze() {
  if (!selectedFileA) {
    showStatus("Please upload Document A first.", "error");
    return;
  }

  const formData = new FormData();
  formData.append("document", selectedFileA);

  try {
    hideStatus();
    setButtonsDisabled(true);
    setProgress(5);
    showStatus("Analyzing document with semantic plagiarism and AI detection...", "info");
    const payload = await postFormWithProgress("/api/analyze", formData);
    renderResults(payload, "analyze");
    showStatus("Analysis complete.", "success");
  } catch (error) {
    showStatus(error.message, "error");
  } finally {
    setButtonsDisabled(false);
    setTimeout(hideProgress, 350);
  }
}

async function runCompare() {
  if (!selectedFileA || !selectedFileB) {
    showStatus("Upload both Document A and Document B to compare.", "error");
    return;
  }

  const formData = new FormData();
  formData.append("assignment1", selectedFileA);
  formData.append("assignment2", selectedFileB);

  try {
    hideStatus();
    setButtonsDisabled(true);
    setProgress(5);
    showStatus("Comparing documents with semantic similarity and AI detection...", "info");
    const payload = await postFormWithProgress("/api/compare", formData);
    renderResults(payload, "compare");
    showStatus("Comparison complete.", "success");
  } catch (error) {
    showStatus(error.message, "error");
  } finally {
    setButtonsDisabled(false);
    setTimeout(hideProgress, 350);
  }
}

bindDropzone({
  input: fileAInput,
  zone: dropA,
  picker: pickAButton,
  nameLabel: fileAName,
  setter: (file) => {
    selectedFileA = file;
  },
});

bindDropzone({
  input: fileBInput,
  zone: dropB,
  picker: pickBButton,
  nameLabel: fileBName,
  setter: (file) => {
    selectedFileB = file;
  },
});

analyzeBtn.addEventListener("click", runAnalyze);
compareBtn.addEventListener("click", runCompare);
exportPdfBtn.addEventListener("click", exportReportPdf);
