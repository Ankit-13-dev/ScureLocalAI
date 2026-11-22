const documentList = document.querySelector("#document-list");
const fileInput = document.querySelector("#file-input");
const dropZone = document.querySelector("#drop-zone");
const uploadStatus = document.querySelector("#upload-status");
const refreshButton = document.querySelector("#refresh-documents");
const scanButton = document.querySelector("#scan-images");
const reindexButton = document.querySelector("#reindex-documents");
const simpleModeButton = document.querySelector("#simple-mode-btn");
const newChatButton = document.querySelector("#new-chat-btn");

// "normal" = precise research-assistant answers, "simple" = plain-language tutor answers.
// Sent with every question so the backend picks the matching system prompt.
let currentMode = "normal";

// Conversation memory: the last turns (and the ids of pictures shown) are sent with every question,
// so follow-ups such as "what is she wearing?" or "show me her" know who "she" is.
let chatHistory = [];
const MAX_HISTORY_MESSAGES = 12; // 6 turns
const messages = document.querySelector("#messages");
const chatForm = document.querySelector("#chat-form");
const questionInput = document.querySelector("#question-input");
const sendButton = document.querySelector("#send-button");

function setStatus(message, state = "info") {
  uploadStatus.textContent = message;
  uploadStatus.className = `status-line ${state}`;
}

function uniqueValues(values) {
  return [...new Set(values.filter((value) => value && value.trim()))];
}

function stripTrailingSources(text) {
  return text.replace(/\n\s*Sources:\s*[\s\S]*$/i, "").trim();
}

function escapeText(value) {
  const element = document.createElement("span");
  element.textContent = value;
  return element.innerHTML;
}

function renderImages(images) {
  const gallery = document.createElement("div");
  gallery.className = "message-images";
  for (const image of images) {
    const figure = document.createElement("figure");
    figure.className = "message-figure";

    const link = document.createElement("a");
    link.href = image.url;
    link.target = "_blank";
    link.rel = "noopener";
    link.title = "Open full size";

    const picture = document.createElement("img");
    picture.src = image.url;
    picture.loading = "lazy";
    picture.alt = image.caption || `Image from ${image.filename}, page ${image.page}`;
    picture.addEventListener("error", () => {
      figure.classList.add("broken");
      figure.textContent = "Image could not be loaded.";
    });
    link.appendChild(picture);
    figure.appendChild(link);

    const caption = document.createElement("figcaption");
    const where = `${image.filename}, page ${image.page}`;
    caption.textContent = image.caption ? `${image.caption} (${where})` : where;
    figure.appendChild(caption);
    gallery.appendChild(figure);
  }
  return gallery;
}

function appendMessage(role, text, sources = [], images = []) {
  const article = document.createElement("article");
  article.className = `message ${role}`;

  const body = document.createElement("div");
  body.className = "message-body";
  const uniqueSources = uniqueValues(sources);
  body.textContent = uniqueSources.length > 0 ? stripTrailingSources(text) : text;

  if (images.length > 0) {
    body.appendChild(renderImages(images));
  }

  if (uniqueSources.length > 0) {
    const sourceBox = document.createElement("div");
    sourceBox.className = "sources";
    sourceBox.textContent = "Sources:";
    for (const source of uniqueSources) {
      const item = document.createElement("span");
      item.textContent = source;
      sourceBox.appendChild(item);
    }
    body.appendChild(sourceBox);
  }

  article.appendChild(body);
  messages.appendChild(article);
  messages.scrollTop = messages.scrollHeight;
  return article;
}

function renderDocuments(documents) {
  documentList.innerHTML = "";

  if (documents.length === 0) {
    const item = document.createElement("li");
    item.className = "document-item";
    item.innerHTML = '<div><div class="document-name">No documents indexed</div></div>';
    documentList.appendChild(item);
    return;
  }

  for (const documentRecord of documents) {
    const item = document.createElement("li");
    item.className = "document-item";
    item.innerHTML = `
      <div>
        <div class="document-name">${escapeText(documentRecord.filename)}</div>
        <div class="document-meta">${documentRecord.chunks} chunks${
          documentRecord.figures ? ` · ${documentRecord.figures} images` : ""
        }</div>
      </div>
      <button class="document-delete" type="button" data-id="${escapeText(documentRecord.id)}">Delete</button>
    `;
    documentList.appendChild(item);
  }
}

async function loadDocuments() {
  const response = await fetch("/api/documents");
  if (!response.ok) {
    throw new Error(`Failed to load documents: ${response.status}`);
  }
  renderDocuments(await response.json());
}

async function uploadDocument(file) {
  const formData = new FormData();
  formData.append("file", file);

  setStatus(`Uploading ${file.name}...`, "busy");
  const response = await fetch("/api/documents", {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(error.detail || `Upload failed: ${response.status}`);
  }

  const result = await response.json();
  const imageNote = result.figures ? `, ${result.figures} images` : "";
  setStatus(`Indexed ${result.filename} (${result.chunks} chunks${imageNote}).`, "success");
}

async function uploadFiles(files) {
  for (const file of files) {
    await uploadDocument(file);
  }
  await loadDocuments();
}

async function deleteDocument(id) {
  const response = await fetch(`/api/documents/${encodeURIComponent(id)}`, {
    method: "DELETE",
  });
  if (!response.ok) {
    throw new Error(`Delete failed: ${response.status}`);
  }
  await loadDocuments();
}

async function sendQuery(question) {
  sendButton.disabled = true;
  const pending = appendMessage("assistant", "Thinking...");

  try {
    const response = await fetch("/api/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        mode: currentMode,
        history: chatHistory.slice(-MAX_HISTORY_MESSAGES),
      }),
    });
    if (!response.ok) {
      const error = await response.json().catch(() => ({}));
      throw new Error(error.detail || `Query failed: ${response.status}`);
    }
    const result = await response.json();
    pending.remove();
    appendMessage("assistant", result.answer, result.sources || [], result.images || []);
    chatHistory.push(
      { role: "user", content: question, images: [] },
      { role: "assistant", content: result.answer, images: (result.images || []).map((image) => image.id) },
    );
    chatHistory = chatHistory.slice(-MAX_HISTORY_MESSAGES);
  } finally {
    sendButton.disabled = false;
    questionInput.focus();
  }
}

fileInput.addEventListener("change", async () => {
  try {
    await uploadFiles([...fileInput.files]);
  } catch (error) {
    setStatus(error.message, "error");
  } finally {
    fileInput.value = "";
  }
});

dropZone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropZone.classList.add("dragging");
});

dropZone.addEventListener("dragleave", () => {
  dropZone.classList.remove("dragging");
});

dropZone.addEventListener("drop", async (event) => {
  event.preventDefault();
  dropZone.classList.remove("dragging");
  try {
    await uploadFiles([...event.dataTransfer.files]);
  } catch (error) {
    setStatus(error.message, "error");
  }
});

refreshButton.addEventListener("click", async () => {
  try {
    await loadDocuments();
  } catch (error) {
    setStatus(error.message, "error");
  }
});

const welcomeMarkup = messages.innerHTML;
newChatButton.addEventListener("click", () => {
  chatHistory = [];
  messages.innerHTML = welcomeMarkup;
  questionInput.focus();
});

simpleModeButton.addEventListener("click", () => {
  const simple = currentMode === "normal";
  currentMode = simple ? "simple" : "normal";
  simpleModeButton.textContent = simple ? "Simple: ON" : "Simple";
  simpleModeButton.classList.toggle("active", simple);
  simpleModeButton.setAttribute("aria-pressed", String(simple));
});

reindexButton.addEventListener("click", async () => {
  if (!window.confirm("Re-read all documents with the current settings? This can take several minutes.")) {
    return;
  }
  reindexButton.disabled = true;
  scanButton.disabled = true;
  setStatus("Rebuilding the index...", "busy");
  try {
    const response = await fetch("/api/documents/reindex", { method: "POST" });
    if (!response.ok) {
      const error = await response.json().catch(() => ({}));
      throw new Error(error.detail || `Rebuild failed: ${response.status}`);
    }
    const result = await response.json();
    await loadDocuments();
    const failed = result.documents.filter((item) => item.error).length;
    setStatus(
      `Rebuilt ${result.documents.length - failed} document(s): ${result.chunks} chunks, ${result.images} images.` +
        (failed ? ` ${failed} failed.` : ""),
      failed ? "error" : "success",
    );
  } catch (error) {
    setStatus(error.message, "error");
  } finally {
    reindexButton.disabled = false;
    scanButton.disabled = false;
  }
});

scanButton.addEventListener("click", async () => {
  scanButton.disabled = true;
  setStatus("Scanning documents for images...", "busy");
  try {
    const response = await fetch("/api/documents/rescan-images", { method: "POST" });
    if (!response.ok) {
      const error = await response.json().catch(() => ({}));
      throw new Error(error.detail || `Scan failed: ${response.status}`);
    }
    const result = await response.json();
    await loadDocuments();
    setStatus(`Indexed ${result.images} images.`, "success");
  } catch (error) {
    setStatus(error.message, "error");
  } finally {
    scanButton.disabled = false;
  }
});

documentList.addEventListener("click", async (event) => {
  const button = event.target.closest(".document-delete");
  if (!button) {
    return;
  }
  try {
    await deleteDocument(button.dataset.id);
    setStatus("Document deleted.", "success");
  } catch (error) {
    setStatus(error.message, "error");
  }
});

chatForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = questionInput.value.trim();
  if (!question) {
    return;
  }

  appendMessage("user", question);
  questionInput.value = "";

  try {
    await sendQuery(question);
  } catch (error) {
    appendMessage("assistant", error.message);
  }
});

questionInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    chatForm.requestSubmit();
  }
});

loadDocuments().catch((error) => setStatus(error.message, "error"));
