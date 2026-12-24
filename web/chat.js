// Ilma AI — Chat আর Code মোডের চ্যাট স্ক্রিন।
// উত্তর একটু একটু করে (streaming) আসে; Code মোডে উত্তরের ফাইলগুলো প্রজেক্ট হিসেবে দেখায়।

import { IlmaProject as Project } from "./project.js";
import { icon } from "./icons.js";
import {
  API, state, saveChats, newChat, deleteChat, findChat, modeOf, esc, timeAgo, readPref, writePref, MODEL_INFO,
} from "./store.js";
import { applyEvent, linkCitations, renderExtras } from "./stream.js";

const MODES = {
  chat: {
    name: "Ilma Chat",
    list: "Chats",
    title: "What would you like to learn today?",
    text: "Chat about anything, learn to code step by step, or build a small game and play it right here.",
    placeholder: "Message Ilma AI…",
    ideas: [
      ["Explain loops in Python", "Python-এ loop কী? সহজ করে উদাহরণ দিয়ে বোঝাও"],
      ["Build a Snake game", "HTML দিয়ে একটা Snake game বানাও"],
      ["Fix a Python error", "TypeError: 'NoneType' object is not subscriptable — মানে কী?"],
    ],
  },
  code: {
    name: "Ilma Code",
    list: "Projects",
    title: "What are we building?",
    text: "Describe your project. Ilma AI plans it, writes every file with a README, and lets you run or download it.",
    placeholder: "Describe the project you want to build…",
    ideas: [
      ["Todo app (HTML, CSS, JS)", "HTML, CSS, JavaScript দিয়ে একটা Todo app বানাও, localStorage-এ সেভ হবে"],
      ["Flask blog with login", "Flask দিয়ে login system সহ একটা blog বানাও"],
      ["Express REST API", "Node.js আর Express দিয়ে একটা REST API বানাও, products-এর CRUD সহ"],
    ],
  },
};

const $ = (id) => document.getElementById(id);
let els;
let mode = "chat";
let currentId = null;
let controller = null; // চলমান উত্তর থামানোর জন্য
let previewHtml = "";
let onChange = () => {};
let nav = (hash) => { location.hash = hash; };

export const isBusy = () => !!controller;

// ---------------------------------------------------------------------------
// Markdown → HTML (ছোট, নিরাপদ: আগে সব escape, তারপর format)
// ---------------------------------------------------------------------------
function inline(s) {
  return esc(s)
    .replace(/`([^`\n]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>");
}

function codeBlockHTML(info, code) {
  const lang = info.trim().split(/\s+/)[0] || "";
  const file = Project.infoToFile(info);
  const runnable = Project.isRunnableHtml(lang, file, code);
  const label = file ? `<span class="file">${esc(file)}</span>` : `<span>${esc(lang || "code")}</span>`;
  return (
    `<div class="code-block"><div class="code-head">${label}<span class="actions">` +
    (runnable ? `<button type="button" class="run">${icon("play", 12)} Run</button>` : "") +
    `<button type="button" class="copy">${icon("copy", 13)} <span>Copy</span></button></span></div>` +
    `<pre><code>${esc(code.replace(/\n$/, ""))}</code></pre></div>`
  );
}

export function renderMarkdown(text) {
  const out = [];
  text.split("```").forEach((part, i) => {
    if (i % 2 === 1) {
      const nl = part.indexOf("\n");
      out.push(codeBlockHTML(nl === -1 ? "" : part.slice(0, nl), nl === -1 ? part : part.slice(nl + 1)));
      return;
    }
    let list = null;
    let para = [];
    const flushPara = () => { if (para.length) { out.push(`<p>${para.map(inline).join("<br>")}</p>`); para = []; } };
    const flushList = () => { if (list) { out.push(`<${list.tag}>${list.items.join("")}</${list.tag}>`); list = null; } };
    for (const line of part.split("\n")) {
      const h = line.match(/^(#{1,4})\s+(.*)/);
      const ul = line.match(/^\s*[-*]\s+(.*)/);
      const ol = line.match(/^\s*\d+[.)]\s+(.*)/);
      if (!line.trim()) { flushPara(); flushList(); }
      else if (h) { flushPara(); flushList(); out.push(`<h4>${inline(h[2])}</h4>`); }
      else if (ul || ol) {
        flushPara();
        const tag = ul ? "ul" : "ol";
        if (!list || list.tag !== tag) { flushList(); list = { tag, items: [] }; }
        list.items.push(`<li>${inline((ul || ol)[1])}</li>`);
      } else { flushList(); para.push(line); }
    }
    flushPara(); flushList();
  });
  return out.join("");
}

// ---------------------------------------------------------------------------
// দেখানো
// ---------------------------------------------------------------------------
const current = () => (currentId ? findChat(currentId) : null);

function renderConvos() {
  const list = state.chats.filter((c) => modeOf(c) === mode);
  els.convosTitle.textContent = MODES[mode].list;
  els.convosList.innerHTML = list.length
    ? ""
    : `<p class="empty-sm">No ${mode === "code" ? "projects" : "chats"} yet.</p>`;
  for (const c of list) {
    const row = document.createElement("div");
    row.className = "convo" + (c.id === currentId ? " active" : "");
    row.innerHTML =
      `<button type="button" class="open"><span class="t">${esc(c.title)}</span><span class="s">${timeAgo(c.updatedAt)}</span></button>` +
      `<button type="button" class="del" aria-label="Delete">${icon("trash", 15)}</button>`;
    row.querySelector(".open").onclick = () => { if (!controller) nav(`#/${mode}/${c.id}`); };
    row.querySelector(".del").onclick = () => {
      if (controller && c.id === currentId) return;
      deleteChat(c.id);
      if (c.id === currentId) nav(`#/${mode}`);
      else renderConvos();
      onChange();
    };
    els.convosList.append(row);
  }
}

function botHTML(m, streaming = false) {
  const label = m.model ? `<div class="msg-model">${esc(m.model)}</div>` : "";
  const { before, after } = renderExtras(m, streaming);
  return label + before + linkCitations(renderMarkdown(m.content), m.sources) + after;
}

// ---------------------------------------------------------------------------
// 🌐 Web আর 🧠 Think বোতাম (শেষ বাছাই মনে থাকে)
// ---------------------------------------------------------------------------
const tools = { web: readPref("web") === "1", think: readPref("think") === "1" };

function renderTools() {
  if (!els) return;
  const webOn = state.webEnabled !== false;
  els.webBtn.hidden = !webOn;
  els.webBtn.setAttribute("aria-pressed", String(tools.web && webOn));
  els.thinkBtn.setAttribute("aria-pressed", String(tools.think));
}

function toggleTool(name) {
  tools[name] = !tools[name];
  writePref(name, tools[name] ? "1" : "0");
  renderTools();
}

// Code মোডে: এই উত্তরে ফাইল থাকলে, এখন পর্যন্ত পুরো প্রজেক্টের কার্ড
function projectCardHTML(chat, index) {
  if (!Project.parseFiles(chat.messages[index].content).length) return "";
  const files = Project.mergeFiles(chat.messages.slice(0, index + 1));
  const canRun = !!Project.findEntry(files);
  const list = [...files.keys()].sort().map((p) => `<li>${esc(p)}</li>`).join("");
  return (
    `<div class="project" data-index="${index}">` +
    `<div class="project-head">${icon("folder", 18)} Project <span class="count">${files.size} files</span></div>` +
    `<ul>${list}</ul><div class="btns">` +
    (canRun ? `<button type="button" class="btn btn-primary proj-run">${icon("play", 14)} Run project</button>` : "") +
    `<button type="button" class="btn proj-zip">${icon("download", 15)} Download ZIP</button></div></div>`
  );
}

function messageEl(m, index, chat) {
  const row = document.createElement("div");
  row.className = `msg ${m.role === "user" ? "user" : "bot"}${m.error ? " error" : ""}`;
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  if (m.role === "user") {
    bubble.textContent = m.content;
  } else {
    bubble.innerHTML = botHTML(m);
    if (modeOf(chat) === "code" && !m.error) bubble.insertAdjacentHTML("beforeend", projectCardHTML(chat, index));
  }
  row.append(bubble);
  return row;
}

function renderWelcome() {
  const cfg = MODES[mode];
  els.welcomeIcon.innerHTML = icon(mode === "code" ? "code" : "chat", 30);
  els.welcomeTitle.textContent = cfg.title;
  els.welcomeText.textContent = cfg.text;
  els.input.placeholder = cfg.placeholder;
  els.suggestions.innerHTML = "";
  for (const [label, prompt] of cfg.ideas) {
    const b = document.createElement("button");
    b.type = "button";
    b.innerHTML = `<b>${esc(label)}</b><span>${esc(prompt)}</span>`;
    b.onclick = () => send(prompt);
    els.suggestions.append(b);
  }
}

function renderMessages() {
  const chat = current();
  els.messages.querySelectorAll(".msg").forEach((n) => n.remove());
  els.welcome.hidden = !!chat?.messages.length;
  els.chatTitle.textContent = chat?.title ?? (mode === "code" ? "New project" : "New chat");
  els.modeChip.innerHTML = `${icon(mode === "code" ? "code" : "chat", 14)} ${MODES[mode].name}`;
  els.modeChip.className = `mode-chip ${mode}`;
  renderWelcome();
  chat?.messages.forEach((m, i) => els.messages.append(messageEl(m, i, chat)));
  scrollDown();
}

function scrollDown() { els.messages.scrollTop = els.messages.scrollHeight; }

/** router থেকে ডাকা হয়: #/chat, #/code, #/chat/<id> */
export function openChat(nextMode, chatId) {
  if (controller) return;
  mode = nextMode === "code" ? "code" : "chat";
  const chat = chatId ? findChat(chatId) : null;
  currentId = chat && modeOf(chat) === mode ? chat.id : null;
  renderConvos();
  renderMessages();
  renderModelPicker();
  els.convos.classList.remove("open");
  setTimeout(() => els.input.focus(), 0);
}

// ---------------------------------------------------------------------------
// পাঠানো আর উত্তর নেওয়া (streaming)
// ---------------------------------------------------------------------------
export async function send(text) {
  text = text.trim();
  if (!text || controller) return;

  let chat = current();
  if (!chat) {
    chat = newChat(mode, text);
    currentId = chat.id;
    history.replaceState(null, "", `#/${mode}/${chat.id}`);
  }
  chat.messages.push({ role: "user", content: text, ts: Date.now() });
  const reply = { role: "assistant", content: "", ts: Date.now() };
  chat.messages.push(reply);
  chat.updatedAt = Date.now();
  saveChats(); renderConvos(); renderMessages(); onChange();

  const bubble = els.messages.lastElementChild.querySelector(".bubble");
  bubble.classList.add("cursor");
  setBusy(true);

  controller = new AbortController();
  try {
    const hist = chat.messages.slice(0, -1).filter((m) => !m.error).map(({ role, content }) => ({ role, content }));
    const res = await fetch(`${API}/api/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        messages: hist, model: state.selectedModel, mode: modeOf(chat),
        web: tools.web && state.webEnabled !== false, think: tools.think,
      }),
      signal: controller.signal,
    });
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      throw new Error(body.detail || `Server error (${res.status})`);
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let nl;
      while ((nl = buf.indexOf("\n")) !== -1) {
        const line = buf.slice(0, nl).trim();
        buf = buf.slice(nl + 1);
        if (!line) continue;
        const ev = JSON.parse(line);
        if (ev.done) continue;
        const atBottom = els.messages.scrollHeight - els.messages.scrollTop - els.messages.clientHeight < 80;
        applyEvent(reply, ev);
        bubble.innerHTML = botHTML(reply, true);
        if (atBottom) scrollDown();
      }
    }
  } catch (err) {
    if (err.name !== "AbortError") {
      if (reply.content) {
        reply.content += `\n\n⚠️ ${err.message}`;
      } else {
        reply.content = `⚠️ ${err.message}`;
        reply.error = true; // শুধু error হলে পরের প্রশ্নে history-তে যাবে না
      }
    }
  } finally {
    controller = null;
    delete reply.status; // অগ্রগতির লাইন শুধু উত্তর আসার সময়
    if (!reply.content) { reply.content = "(Stopped)"; reply.error = true; }
    chat.updatedAt = Date.now();
    saveChats();
    setBusy(false);
    const atBottom = els.messages.scrollHeight - els.messages.scrollTop - els.messages.clientHeight < 80;
    const top = els.messages.scrollTop;
    renderConvos();
    renderMessages();
    if (!atBottom) els.messages.scrollTop = top;
    onChange();
  }
}

function setBusy(busy) {
  els.send.classList.toggle("stop", busy);
  els.send.innerHTML = icon(busy ? "stop" : "send", 18);
  els.send.setAttribute("aria-label", busy ? "Stop" : "Send");
  updateSendState();
}

function updateSendState() {
  els.send.disabled = !controller && !els.input.value.trim();
}

// ---------------------------------------------------------------------------
// মডেল বেছে নেওয়া
// ---------------------------------------------------------------------------
export function selectModel(id) {
  state.selectedModel = id;
  writePref("model", id);
  renderModelPicker();
  onChange();
}

export function renderModelPicker() {
  if (!els) return;
  renderTools();
  const cur = state.models.find((m) => m.id === state.selectedModel);
  els.modelName.textContent = cur ? cur.name.replace(/^Ilma AI /, "") : "Ilma AI";
  els.modelMenu.innerHTML = "";
  for (const m of state.models) {
    const info = MODEL_INFO[m.id] ?? {};
    const opt = document.createElement("button");
    opt.type = "button";
    opt.className = "model-opt";
    opt.setAttribute("role", "option");
    opt.setAttribute("aria-selected", String(m.id === state.selectedModel));
    opt.disabled = m.status === "off";
    const status = m.id === state.selectedModel ? icon("check", 16) : m.status === "ready" ? "" : esc(m.detail);
    opt.innerHTML =
      `<span class="mi" style="--tint:${info.tint ?? "var(--accent)"}">${icon(info.icon ?? "sparkle", 16)}</span>` +
      `<span class="n">${esc(m.name)}</span><span class="s">${status}</span>` +
      `<span class="t">${esc(info.title ? `${info.title} — ${info.blurb}` : m.tagline)}</span>`;
    opt.onclick = () => { selectModel(m.id); toggleModelMenu(false); };
    els.modelMenu.append(opt);
  }
}

function toggleModelMenu(open) {
  els.modelMenu.hidden = !open;
  els.modelBtn.setAttribute("aria-expanded", String(open));
}

// ---------------------------------------------------------------------------
// চালিয়ে দেখা (sandbox করা iframe) আর ZIP
// ---------------------------------------------------------------------------
export function openPreview(html, title) {
  previewHtml = html;
  els.previewTitle.textContent = title;
  els.previewFrame.srcdoc = html;
  els.preview.showModal();
}

export function downloadZip(files, title) {
  const name = title.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "").slice(0, 40) || "ilma-project";
  const url = URL.createObjectURL(Project.makeZip(files));
  const a = document.createElement("a");
  a.href = url;
  a.download = `${name}.zip`;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

// ---------------------------------------------------------------------------
export function initChat(opts = {}) {
  onChange = opts.onChange ?? onChange;
  nav = opts.navigate ?? nav;
  els = {
    convos: $("convos"), convosTitle: $("convosTitle"), convosList: $("convosList"), convosToggle: $("convosToggle"),
    newChatBtn: $("newChatBtn"), chatTitle: $("chatTitle"), modeChip: $("modeChip"),
    messages: $("messages"), welcome: $("welcome"), welcomeIcon: $("welcomeIcon"),
    welcomeTitle: $("welcomeTitle"), welcomeText: $("welcomeText"), suggestions: $("suggestions"),
    composer: $("composer"), input: $("input"), send: $("sendBtn"),
    webBtn: $("webBtn"), thinkBtn: $("thinkBtn"),
    modelBtn: $("modelBtn"), modelName: $("modelName"), modelMenu: $("modelMenu"),
    preview: $("preview"), previewTitle: $("previewTitle"), previewFrame: $("previewFrame"),
    previewClose: $("previewClose"), previewReload: $("previewReload"),
  };

  els.webBtn.onclick = () => toggleTool("web");
  els.thinkBtn.onclick = () => toggleTool("think");
  renderTools();
  els.composer.addEventListener("submit", (e) => {
    e.preventDefault();
    if (controller) { controller.abort(); return; }
    const text = els.input.value;
    els.input.value = "";
    autoGrow();
    send(text);
  });
  els.input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      els.composer.requestSubmit();
    }
  });
  const autoGrow = () => {
    els.input.style.height = "auto";
    els.input.style.height = `${els.input.scrollHeight}px`;
    updateSendState();
  };
  els.input.addEventListener("input", autoGrow);

  els.newChatBtn.onclick = () => { if (!controller) nav(`#/${mode}`); };
  els.convosToggle.onclick = () => els.convos.classList.toggle("open");

  els.modelBtn.onclick = (e) => { e.stopPropagation(); toggleModelMenu(els.modelMenu.hidden); };
  document.addEventListener("click", (e) => { if (!e.target.closest(".model-picker")) toggleModelMenu(false); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") toggleModelMenu(false); });

  els.preview.addEventListener("close", () => { els.previewFrame.srcdoc = ""; });
  els.previewClose.onclick = () => els.preview.close();
  els.previewReload.onclick = () => {
    els.previewFrame.srcdoc = "";
    requestAnimationFrame(() => { els.previewFrame.srcdoc = previewHtml; });
  };

  els.messages.addEventListener("click", async (e) => {
    const copy = e.target.closest(".copy");
    if (copy) {
      const code = copy.closest(".code-block").querySelector("code").textContent;
      const label = copy.querySelector("span");
      try { await navigator.clipboard.writeText(code); label.textContent = "Copied"; }
      catch { label.textContent = "Failed"; }
      setTimeout(() => { label.textContent = "Copy"; }, 1500);
      return;
    }
    const run = e.target.closest(".run");
    if (run) {
      const block = run.closest(".code-block");
      const name = block.querySelector(".code-head > span")?.textContent || "HTML";
      openPreview(block.querySelector("code").textContent, name);
      return;
    }
    const card = e.target.closest(".project");
    const chat = current();
    if (!card || !chat) return;
    const files = Project.mergeFiles(chat.messages.slice(0, Number(card.dataset.index) + 1));
    if (e.target.closest(".proj-run")) {
      const html = Project.buildPreview(files);
      if (html) openPreview(html, chat.title);
    } else if (e.target.closest(".proj-zip")) {
      downloadZip(files, chat.title);
    }
  });

  setBusy(false);
}
