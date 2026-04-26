const API = "http://localhost:8000";

let state = {
  mode:            "single",
  selectedMeeting: null,
  allMeetings:     [],
  chatHistory:     [],
  topicsOpen:      false,
};

// ─── Init ────────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", async () => {
  await checkHealth();
  await loadMeetings();
});

// ─── Health Check ────────────────────────────────────────────
async function checkHealth() {
  try {
    const res  = await fetch(`${API}/api/health`);
    const data = await res.json();
    const dot  = document.getElementById("statusDot");
    const text = document.getElementById("statusText");
    if (data.status === "ok") {
      dot.className    = "status-dot ok";
      text.textContent = "Connected";
    } else {
      dot.className    = "status-dot error";
      text.textContent = "Error";
    }
  } catch {
    document.getElementById("statusDot").className   = "status-dot error";
    document.getElementById("statusText").textContent = "Backend offline";
  }
}

// ─── Load Meetings ───────────────────────────────────────────
async function loadMeetings() {
  try {
    const res = await fetch(`${API}/api/meetings`);
    state.allMeetings = await res.json();
    renderInfoMeetings(state.allMeetings);
    renderChatMeetings(state.allMeetings);
  } catch (e) {
    document.getElementById("infoMeetingsList").innerHTML =
      `<div style="color:#f05252;font-size:0.85rem;padding:12px">Failed to load: ${e.message}</div>`;
  }
}

// ─── Render Info Meetings ────────────────────────────────────
function renderInfoMeetings(meetings) {
  const list  = document.getElementById("infoMeetingsList");
  const count = document.getElementById("infoCount");
  count.textContent = `${meetings.length} of ${state.allMeetings.length} meetings`;

  if (!meetings.length) {
    list.innerHTML = `<div style="color:#7c7ca8;font-size:0.85rem;padding:12px;text-align:center">No meetings found</div>`;
    return;
  }

  const frag = document.createDocumentFragment();
  meetings.slice(0, 80).forEach((m, i) => {
    const item = document.createElement("div");
    item.className = "info-meeting-item";

    const header = document.createElement("div");
    header.className = "info-meeting-header";
    header.setAttribute("onclick", `toggleInfoMeeting('info_${i}')`);
    header.innerHTML = `
      <div>
        <div class="info-meeting-id-text">${escHtml(m.meeting_id)}</div>
        <div class="info-meeting-date">📅 ${escHtml(m.date || "Unknown")} &nbsp;·&nbsp; 🏙️ ${escHtml(m.city || "Unknown")}</div>
      </div>
      <span class="info-chevron" id="chevron_info_${i}">▼</span>
    `;

    const panel = document.createElement("div");
    panel.className = "info-topics-list";
    panel.id = `info_${i}`;
    panel.innerHTML = `<div class="loading-spinner"></div>`;

    item.appendChild(header);
    item.appendChild(panel);
    frag.appendChild(item);
  });

  list.innerHTML = "";
  list.appendChild(frag);
}

async function toggleInfoMeeting(id) {
  const panel   = document.getElementById(id);
  const chevron = document.getElementById(`chevron_${id}`);
  const header  = panel.previousElementSibling;
  const isOpen  = panel.classList.contains("open");

  if (isOpen) {
    panel.classList.remove("open");
    chevron.classList.remove("open");
    header.classList.remove("open");
    return;
  }

  panel.classList.add("open");
  chevron.classList.add("open");
  header.classList.add("open");

  if (panel.querySelector(".loading-spinner")) {
    const meetingId = header.querySelector(".info-meeting-id-text").textContent;
    try {
      const res    = await fetch(`${API}/api/meetings/${encodeURIComponent(meetingId)}`);
      const data   = await res.json();
      const topics = data.topics || [];
      panel.innerHTML = topics.length
        ? topics.map(t => `<div class="info-topic-item">• ${escHtml(t.topic_title.substring(0, 140))}</div>`).join("")
        : `<div class="info-topic-item" style="color:#7c7ca8">No topics found.</div>`;
    } catch {
      panel.innerHTML = `<div class="info-topic-item" style="color:#f05252">Failed to load topics.</div>`;
    }
  }
}

// ─── Render Chat Meetings ────────────────────────────────────
function renderChatMeetings(meetings) {
  const list = document.getElementById("chatMeetingsList");
  if (!meetings.length) {
    list.innerHTML = `<div style="color:#7c7ca8;font-size:0.85rem;padding:12px;text-align:center">No meetings found</div>`;
    return;
  }
  list.innerHTML = meetings.slice(0, 80).map(m => `
    <button
      class="chat-meeting-btn ${state.selectedMeeting === m.meeting_id ? 'selected' : ''}"
      id="btn_${m.meeting_id}"
      onclick="selectMeeting('${escHtml(m.meeting_id)}')"
    >
      <div class="chat-meeting-btn-id">${escHtml(m.meeting_id)}</div>
      <div class="chat-meeting-btn-date">${escHtml(m.date || "Unknown date")}</div>
    </button>
  `).join("");
}

// ─── Filter ──────────────────────────────────────────────────
function filterInfoMeetings() {
  const term = document.getElementById("infoSearch").value.toLowerCase();
  renderInfoMeetings(state.allMeetings.filter(m =>
    !term || m.meeting_id.toLowerCase().includes(term) || (m.date || "").includes(term)
  ));
}

function filterChatMeetings() {
  const term = document.getElementById("chatSearch").value.toLowerCase();
  renderChatMeetings(state.allMeetings.filter(m =>
    !term || m.meeting_id.toLowerCase().includes(term) || (m.date || "").includes(term)
  ));
}

// ─── Select Meeting ──────────────────────────────────────────
async function selectMeeting(meetingId) {
  state.selectedMeeting = meetingId;
  state.chatHistory     = [];

  document.querySelectorAll(".chat-meeting-btn").forEach(b => b.classList.remove("selected"));
  const btn = document.getElementById(`btn_${meetingId}`);
  if (btn) btn.classList.add("selected");

  document.getElementById("mainTitle").textContent  = meetingId;
  document.getElementById("mainSub").textContent    = "Loading meeting info...";
  document.getElementById("contextIcon").textContent = "🎯";
  document.getElementById("contextPills").innerHTML  = "";
  renderChatHistory();

  try {
    const res  = await fetch(`${API}/api/meetings/${encodeURIComponent(meetingId)}`);
    const data = await res.json();

    document.getElementById("mainSub").textContent = `${data.date || "Unknown date"} · ${data.city || "Unknown city"}`;

    const pills = document.getElementById("contextPills");
    pills.innerHTML = `
      <span class="context-pill">📝 ${(data.topics || []).length} Topics</span>
    `;

    const topicsSection = document.getElementById("topicsSection");
    topicsSection.classList.remove("hidden");
    document.getElementById("topicsTitle").textContent = `📋 Topics (${(data.topics || []).length})`;

    document.getElementById("topicsList").innerHTML = (data.topics || []).map((t, i) => `
      <div class="topic-row">
        <span class="topic-num">${i + 1}.</span>
        <span class="topic-ts">${escHtml(t.start_ts || "00:00:00")}</span>
        <span class="topic-title">${escHtml(t.topic_title.substring(0, 130))}</span>
      </div>
    `).join("");

  } catch {
    document.getElementById("mainSub").textContent = "Could not load meeting details";
    showToast("Failed to load meeting details", "error");
  }
}

// ─── Mode Toggle ─────────────────────────────────────────────
function setMode(mode) {
  state.mode = mode;
  document.getElementById("modeSingle").classList.toggle("active", mode === "single");
  document.getElementById("modeCross").classList.toggle("active",  mode === "cross");

  const chatList    = document.getElementById("chatMeetingsList");
  const crossNotice = document.getElementById("crossModeNotice");

  if (mode === "cross") {
    state.selectedMeeting = null;
    crossNotice.classList.remove("hidden");
    chatList.classList.add("hidden");
    document.getElementById("contextIcon").textContent = "🌐";
    document.getElementById("mainTitle").textContent   = "Cross-Meeting Query";
    document.getElementById("mainSub").textContent     = "Searching across all meetings";
    document.getElementById("contextPills").innerHTML  = "";
    document.getElementById("topicsSection").classList.add("hidden");
  } else {
    crossNotice.classList.add("hidden");
    chatList.classList.remove("hidden");
  }

  renderChatHistory();
}

// ─── Topics Toggle ───────────────────────────────────────────
function toggleTopics() {
  state.topicsOpen = !state.topicsOpen;
  document.getElementById("topicsList").classList.toggle("open", state.topicsOpen);
  document.getElementById("topicsChevron").classList.toggle("open", state.topicsOpen);
}

// ─── Prefill Query ───────────────────────────────────────────
function prefillQuery(btn) {
  const input = document.getElementById("chatInput");
  input.value = btn.textContent;
  input.focus();
}

// ─── Send Query ──────────────────────────────────────────────
async function sendQuery() {
  const input    = document.getElementById("chatInput");
  const question = input.value.trim();
  if (!question) return;

  if (state.mode === "single" && !state.selectedMeeting) {
    showToast("Please select a meeting first", "error");
    return;
  }

  input.value = "";
  state.chatHistory.push({ role: "user", content: question });
  renderChatHistory();

  const thinkingId = "thinking_" + Date.now();
  appendThinking(thinkingId);

  const sendBtn = document.getElementById("sendBtn");
  sendBtn.disabled = true;

  try {
    const res = await fetch(`${API}/api/query`, {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify({
        question,
        mode:       state.mode,
        meeting_id: state.mode === "single" ? state.selectedMeeting : null,
      }),
    });

    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || `HTTP ${res.status}`);
    }

    const result = await res.json();
    document.getElementById(thinkingId)?.remove();
    state.chatHistory.push({ role: "bot", ...result });
    renderChatHistory();

  } catch (e) {
    document.getElementById(thinkingId)?.remove();
    state.chatHistory.push({ role: "error", content: `❌ Query failed: ${e.message}` });
    renderChatHistory();
  } finally {
    sendBtn.disabled = false;
    input.focus();
  }
}

// ─── Render Chat History ─────────────────────────────────────
function renderChatHistory() {
  const win   = document.getElementById("chatWindow");
  const empty = document.getElementById("chatEmpty");

  win.querySelectorAll(".msg-wrap").forEach(el => el.remove());

  if (!state.chatHistory.length) {
    empty.classList.remove("hidden");
    return;
  }

  empty.classList.add("hidden");

  const wrap = document.createElement("div");
  wrap.className = "msg-wrap";
  state.chatHistory.forEach((item, idx) => {
    wrap.appendChild(buildMessageEl(item, idx));
  });
  win.appendChild(wrap);
  win.scrollTop = win.scrollHeight;
}

function buildMessageEl(item, idx) {
  const div = document.createElement("div");
  div.className = "chat-message";

  if (item.role === "user") {
    div.innerHTML = `
      <div class="avatar user">🧑</div>
      <div class="bubble">
        <div class="bubble-label">You</div>
        <div class="bubble-body user-body">${escHtml(item.content)}</div>
      </div>
    `;
    return div;
  }

  if (item.role === "error") {
    div.innerHTML = `
      <div class="avatar bot">🤖</div>
      <div class="bubble">
        <div class="bubble-label">Assistant</div>
        <div class="bubble-body" style="color:#e63946">${escHtml(item.content)}</div>
      </div>
    `;
    return div;
  }

  const intent    = (item.intent || "general").replace(/_/g, " ").replace(/\b\w/g, c => c.toUpperCase());
  const tools     = item.tools_used || [];
  const citations = item.citations  || [];
  const answer    = item.answer     || "";
  const model     = item.model      || "";

  const badges = `
    <span class="badge-intent">🔍 ${escHtml(intent)}</span>
    ${tools.map(t => `<span class="badge-tool">⚙️ ${escHtml(t)}</span>`).join("")}
  `;

  const citationCards = citations.map(c => `
    <div class="citation-card">
      📁 <b>Meeting:</b> ${escHtml(c.meeting_id || "")}  |  📅 <b>Date:</b> ${escHtml(c.date || "N/A")}<br>
      📎 <b>Topic:</b> ${escHtml((c.topic || "").substring(0, 120))}<br>
      🎤 <b>Speaker:</b> ${escHtml(c.speaker || "")}  |  ⏱️ <b>Time:</b> ${escHtml(c.time_range || "")}
    </div>
  `).join("");

  const citationsHtml = citations.length ? `
    <div class="citations-toggle" onclick="toggleCitations(this)">
      📌 ${citations.length} source reference(s) <span>▼</span>
    </div>
    <div class="citations-list">${citationCards}</div>
  ` : "";

  div.innerHTML = `
    <div class="avatar bot">🤖</div>
    <div class="bubble">
      <div class="bubble-label">Assistant</div>
      <div class="bubble-body">
        <div class="bubble-badges">${badges}</div>
        <div>${formatAnswer(answer)}</div>
        ${citationsHtml}
        ${model ? `<div class="model-caption">🤖 ${escHtml(model)}</div>` : ""}
      </div>
    </div>
  `;

  return div;
}

function toggleCitations(el) {
  const list    = el.nextElementSibling;
  const chevron = el.querySelector("span");
  const isOpen  = list.style.display === "flex";
  list.style.display       = isOpen ? "none" : "flex";
  list.style.flexDirection = "column";
  list.style.gap           = "6px";
  chevron.textContent      = isOpen ? "▼" : "▲";
}

// ─── Thinking ────────────────────────────────────────────────
function appendThinking(id) {
  const win = document.getElementById("chatWindow");

  let wrap = win.querySelector(".msg-wrap");
  if (!wrap) {
    wrap = document.createElement("div");
    wrap.className = "msg-wrap";
    document.getElementById("chatEmpty").classList.add("hidden");
    win.appendChild(wrap);
  }

  const div = document.createElement("div");
  div.className = "chat-message";
  div.id = id;
  div.innerHTML = `
    <div class="avatar bot">🤖</div>
    <div class="bubble">
      <div class="bubble-label">Assistant</div>
      <div class="bubble-body">
        <div class="thinking-dots"><span></span><span></span><span></span></div>
      </div>
    </div>
  `;
  wrap.appendChild(div);
  win.scrollTop = win.scrollHeight;
}

// ─── Clear ───────────────────────────────────────────────────
function clearChat() {
  state.chatHistory = [];
  renderChatHistory();
}

// ─── Tab Switch ──────────────────────────────────────────────
function switchTab(tab) {
  document.getElementById("tabInfo").classList.toggle("active", tab === "info");
  document.getElementById("tabChat").classList.toggle("active", tab === "chat");
  document.getElementById("tabInfoBtn").classList.toggle("active", tab === "info");
  document.getElementById("tabChatBtn").classList.toggle("active", tab === "chat");
}

// ─── Toast ───────────────────────────────────────────────────
function showToast(message, type = "") {
  document.querySelector(".toast")?.remove();
  const toast = document.createElement("div");
  toast.className = `toast ${type}`;
  toast.textContent = message;
  document.body.appendChild(toast);
  setTimeout(() => toast.remove(), 3000);
}

// ─── Utilities ───────────────────────────────────────────────
function escHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function formatAnswer(text) {
  return escHtml(text)
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/^## (.+)$/gm,   "<br><strong style='font-size:0.95rem'>$1</strong>")
    .replace(/^### (.+)$/gm,  "<br><strong>$1</strong>")
    .replace(/^- (.+)$/gm,    "• $1")
    .replace(/\n/g, "<br>");
}