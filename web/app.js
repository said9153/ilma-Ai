// Ilma AI — Website-এর মূল অংশ: পেজ বদলানো (router), হোম ড্যাশবোর্ড, প্রজেক্ট,
// হিস্ট্রি, সেটিংস, সার্চ, নোটিফিকেশন আর তিনটা থিম (Neo Dark, Dark, Light)।

import { icon, glossyIcon } from "./icons.js";
import { IlmaProject as Project } from "./project.js";
import {
  API, state, saveChats, deleteChat, modeOf, esc, timeAgo, isToday, readPref, writePref, userName, MODEL_INFO,
} from "./store.js";
import * as chat from "./chat.js";

const $ = (id) => document.getElementById(id);
const THEMES = ["neo", "dark", "light"];
const THEME_COLOR = { neo: "#07051a", dark: "#0e1015", light: "#f4f5fb" };

// ---------------------------------------------------------------------------
// আইকন বসানো: <span data-icon="home"> → SVG
// ---------------------------------------------------------------------------
function fillIcons(root = document) {
  root.querySelectorAll("[data-icon]").forEach((el) => {
    el.innerHTML = icon(el.dataset.icon, Number(el.dataset.size) || 20);
  });
}

// ---------------------------------------------------------------------------
// থিম
// ---------------------------------------------------------------------------
function setTheme(t) {
  if (!THEMES.includes(t)) t = "neo";
  document.documentElement.dataset.theme = t;
  writePref("theme", t);
  document.querySelector('meta[name="theme-color"]').content = THEME_COLOR[t];
  document.querySelectorAll("[data-theme-opt]").forEach((b) => {
    const on = b.dataset.themeOpt === t;
    b.setAttribute(b.getAttribute("role") === "radio" ? "aria-checked" : "aria-pressed", String(on));
  });
}

document.addEventListener("click", (e) => {
  const b = e.target.closest("[data-theme-opt]");
  if (b) setTheme(b.dataset.themeOpt);
});

// ---------------------------------------------------------------------------
// Router: #/home, #/chat[/id], #/code[/id], #/projects, #/history, #/settings[/section]
// ---------------------------------------------------------------------------
const VIEWS = ["home", "chat", "projects", "history", "settings"];

function route() {
  const [, page = "home", sub] = (location.hash || "#/home").split("/");
  const view = page === "code" ? "chat" : VIEWS.includes(page) ? page : "home";

  for (const v of VIEWS) $(`view-${v}`).hidden = v !== view;
  document.querySelectorAll(".nav-item").forEach((a) => {
    a.classList.toggle("active", a.dataset.view === (page === "code" ? "code" : view));
  });
  document.body.dataset.view = view;
  closeNav();

  if (view === "chat") chat.openChat(page, sub);
  else if (view === "home") renderHome();
  else if (view === "projects") renderProjects();
  else if (view === "history") renderHistory();
  else if (view === "settings") {
    renderSettings();
    const target = sub && $(`set-${sub}`);
    if (target) setTimeout(() => target.scrollIntoView({ behavior: "smooth", block: "start" }), 0);
  }
  if (view !== "settings" && view !== "chat") document.querySelector(".main").scrollTop = 0;
}

function navigate(hash) {
  if (location.hash !== hash) history.pushState(null, "", hash);
  route();
}

window.addEventListener("popstate", route);
window.addEventListener("hashchange", route);

document.addEventListener("click", (e) => {
  const a = e.target.closest("a[data-link]");
  if (!a || e.ctrlKey || e.metaKey || e.shiftKey) return;
  e.preventDefault();
  navigate(a.getAttribute("href"));
});

// মোবাইলে সাইডবার
const openNav = () => $("nav").classList.add("open");
const closeNav = () => $("nav").classList.remove("open");
$("menuBtn").onclick = openNav;
$("scrim").onclick = closeNav;

// ---------------------------------------------------------------------------
// Home
// ---------------------------------------------------------------------------
function homeModels() {
  // হোমে দ্রুত থেকে শক্তিশালী: Spark, Flow, Summit
  return [...state.models].reverse();
}

function modelBadge(m) {
  if (m.status === "off") return { cls: "soon", text: "Soon" };
  if (m.status === "downloading") return { cls: "dl", text: m.detail.replace(/^Downloading\s*/i, "") || "…" };
  if (m.status === "error") return { cls: "off", text: "Offline" };
  if (state.plansEnabled) return { cls: m.tier, text: { free: "Free", pro: "Pro", max: "Max" }[m.tier] ?? m.tier };
  return { cls: "free", text: "Free" };
}

function renderModelCards() {
  const wrap = $("modelCards");
  const models = homeModels();
  if (!models.length) {
    wrap.innerHTML = `<p class="empty-sm">Connecting to the Ilma AI server…</p>`;
    return;
  }
  const grads = { spark: ["#fde047", "#f59e0b"], flow: ["#f0abfc", "#a855f7"], summit: ["#67e8f9", "#3b82f6"] };
  wrap.innerHTML = models.map((m) => {
    const info = MODEL_INFO[m.id] ?? { icon: "sparkle", title: m.tagline, blurb: "", tint: "#8b5cf6" };
    const [g1, g2] = grads[m.id] ?? ["#c4b5fd", "#8b5cf6"];
    const badge = modelBadge(m);
    const selected = m.id === state.selectedModel;
    return `<button type="button" class="model-card${selected ? " selected" : ""}" data-model="${esc(m.id)}"
        style="--tint:${info.tint}" ${m.status === "off" ? "disabled" : ""} aria-pressed="${selected}">
      <span class="mc-top">${glossyIcon(info.icon, g1, g2, 40)}
        <span class="mc-name"><b>${esc(m.name.replace(/^Ilma AI /, ""))}</b><small>${esc(info.title)}</small></span>
        <span class="badge ${badge.cls}">${esc(badge.text)}</span></span>
      <span class="mc-blurb">${esc(info.blurb)}</span>
      <span class="mc-sel">${selected ? `${icon("check", 14)} Selected` : "Use this model"}</span>
      <svg class="wave" viewBox="0 0 200 60" preserveAspectRatio="none" aria-hidden="true"><path d="M0 45 C40 20 70 60 110 35 S170 10 200 25 V60 H0Z"/></svg>
    </button>`;
  }).join("");
}

$("modelCards").addEventListener("click", (e) => {
  const card = e.target.closest(".model-card");
  if (card && !card.disabled) chat.selectModel(card.dataset.model);
});

function renderUsage() {
  const msgs = state.chats.flatMap((c) => c.messages).filter((m) => m.role === "user" && isToday(m.ts)).length;
  const sessions = state.chats.filter((c) => modeOf(c) === "code" && isToday(c.updatedAt)).length;
  const pct = (n) => Math.min(100, 8 + n * 6);
  $("usageCard").innerHTML = `
    <header class="card-head"><span class="head-ic" data-icon="chart"></span><div><h2>Your Usage</h2></div></header>
    <div class="meter"><span>Messages Today</span><b>${msgs} <i>/ ∞</i></b><div class="bar"><i style="width:${pct(msgs)}%"></i></div></div>
    <div class="meter cyan"><span>Code Sessions</span><b>${sessions} <i>/ ∞</i></b><div class="bar"><i style="width:${pct(sessions)}%"></i></div></div>
    <span class="ok-pill">Unlimited Access</span>
    <a class="plan-row" href="#/settings/models" data-link>
      <span class="crown" data-icon="crown"></span>
      <span><b>Free Plan</b><small>Explore all features for free!</small></span>
      <span data-icon="chevron"></span>
    </a>`;
  fillIcons($("usageCard"));
}

function chatIcon(c) {
  if (modeOf(c) !== "code") return ["chat", "purple"];
  return hasFiles(c) ? ["folder", "amber"] : ["code", "blue"];
}

const hasFiles = (c) => c.messages.some((m) => m.role === "assistant" && Project.parseFiles(m.content).length);

function renderActivity() {
  const list = $("activityList");
  const items = state.chats.slice(0, 5);
  if (!items.length) {
    list.innerHTML = `<div class="empty">
      <p>No activity yet. Start a chat or build your first project.</p>
      <a class="btn btn-primary btn-sm" href="#/chat" data-link>${icon("chat", 16)}Start Chat</a></div>`;
    return;
  }
  list.innerHTML = items.map((c) => {
    const [ic, color] = chatIcon(c);
    const sub = modeOf(c) === "code" && hasFiles(c) ? `Built a project · ${timeAgo(c.updatedAt)}` : timeAgo(c.updatedAt);
    return `<a class="act" href="#/${modeOf(c)}/${esc(c.id)}" data-link>
      <span class="act-ic ${color}">${icon(ic, 18)}</span>
      <span class="act-txt"><b>${esc(c.title)}</b><small>${esc(sub)}</small></span>
      ${icon("chevron", 18)}</a>`;
  }).join("");
}

function renderBanner() {
  const b = $("banner");
  b.innerHTML = state.plansEnabled
    ? `<span class="crown big" data-icon="crown"></span>
       <div><b>Go Pro – Unlock the Full Power of Ilma AI</b><small>Get higher limits, advanced models and more features.</small></div>
       <a class="btn btn-primary" href="#/settings/models" data-link>Upgrade Now <span data-icon="arrow"></span></a>`
    : `<span class="crown big" data-icon="crown"></span>
       <div><b>Everything is free right now</b><small>All models and features are unlocked for everyone. Pro plans will come later.</small></div>
       <a class="btn btn-primary" href="#/code" data-link>Start Building <span data-icon="arrow"></span></a>`;
  fillIcons(b);
}

function renderPlanCard() {
  const p = $("planCard");
  p.innerHTML = state.plansEnabled
    ? `<b><span data-icon="crown"></span>Upgrade Plan</b><p>Unlock more power with Pro plans</p>
       <a class="btn btn-primary btn-block" href="#/settings/models" data-link>View Plans <span data-icon="arrow"></span></a>`
    : `<b><span data-icon="crown"></span>Free Plan</b><p>Every model and feature is unlocked for you.</p>
       <a class="btn btn-primary btn-block" href="#/settings/models" data-link>Explore Models <span data-icon="arrow"></span></a>`;
  fillIcons(p);
}

function renderUser() {
  const name = userName();
  $("userName").textContent = name;
  $("avatar").textContent = name.trim()[0]?.toUpperCase() ?? "G";
  $("userPlan").textContent = "Free Plan";
  $("welcomePill").textContent = `Welcome back, ${name} 👋`;
}

function renderHome() {
  renderUser();
  renderUsage();
  renderModelCards();
  renderActivity();
  renderBanner();
}

// ---------------------------------------------------------------------------
// Projects
// ---------------------------------------------------------------------------
function renderProjects() {
  const grid = $("projectGrid");
  const projects = state.chats.filter((c) => modeOf(c) === "code" && hasFiles(c));
  if (!projects.length) {
    grid.innerHTML = `<div class="empty card">
      <span class="empty-art">${glossyIcon("folder", "#fcd34d", "#f59e0b", 56)}</span>
      <h2>No projects yet</h2><p>Describe an app or website in Ilma Code and it will appear here.</p>
      <a class="btn btn-primary" href="#/code" data-link>${icon("code", 16)}Start Coding</a></div>`;
    return;
  }
  grid.innerHTML = projects.map((c) => {
    const files = Project.mergeFiles(c.messages);
    const chips = [...files.keys()].slice(0, 4).map((f) => `<span class="chip">${esc(f)}</span>`).join("");
    const more = files.size > 4 ? `<span class="chip muted">+${files.size - 4}</span>` : "";
    const canRun = !!Project.findEntry(files);
    return `<article class="card proj" data-id="${esc(c.id)}">
      <header>${glossyIcon("folder", "#fcd34d", "#f59e0b", 34)}<div><b>${esc(c.title)}</b><small>${files.size} files · ${timeAgo(c.updatedAt)}</small></div></header>
      <div class="chips">${chips}${more}</div>
      <div class="btns">
        <a class="btn btn-sm" href="#/code/${esc(c.id)}" data-link>${icon("code", 15)}Open</a>
        ${canRun ? `<button type="button" class="btn btn-sm btn-primary" data-act="run">${icon("play", 13)}Run</button>` : ""}
        <button type="button" class="btn btn-sm" data-act="zip">${icon("download", 15)}ZIP</button>
      </div></article>`;
  }).join("");
}

$("projectGrid").addEventListener("click", (e) => {
  const btn = e.target.closest("[data-act]");
  if (!btn) return;
  const c = state.chats.find((x) => x.id === btn.closest(".proj").dataset.id);
  if (!c) return;
  const files = Project.mergeFiles(c.messages);
  if (btn.dataset.act === "run") chat.openPreview(Project.buildPreview(files), c.title);
  else chat.downloadZip(files, c.title);
});

// ---------------------------------------------------------------------------
// History
// ---------------------------------------------------------------------------
let historyFilter = "all";

function snippet(c) {
  const last = [...c.messages].reverse().find((m) => !m.error);
  return (last?.content ?? "").replace(/```[\s\S]*?(```|$)/g, " [code] ").replace(/\s+/g, " ").trim().slice(0, 110);
}

function renderHistory() {
  const q = $("historySearch").value.trim().toLowerCase();
  const items = state.chats.filter((c) =>
    (historyFilter === "all" || modeOf(c) === historyFilter) &&
    (!q || c.title.toLowerCase().includes(q) || c.messages.some((m) => m.content.toLowerCase().includes(q))));
  $("historyTabs").querySelectorAll("button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.filter === historyFilter)));
  $("historyList").innerHTML = items.length
    ? items.map((c) => {
      const [ic, color] = chatIcon(c);
      return `<div class="hist" data-id="${esc(c.id)}">
        <a class="hist-open" href="#/${modeOf(c)}/${esc(c.id)}" data-link>
          <span class="act-ic ${color}">${icon(ic, 18)}</span>
          <span class="act-txt"><b>${esc(c.title)}</b><small>${esc(snippet(c))}</small></span>
          <span class="hist-meta"><span class="tag ${modeOf(c)}">${modeOf(c) === "code" ? "Code" : "Chat"}</span>${timeAgo(c.updatedAt)}</span>
        </a>
        <button type="button" class="icon-btn del" aria-label="Delete">${icon("trash", 17)}</button></div>`;
    }).join("")
    : `<p class="empty-sm pad">${q ? "Nothing matches your filter." : "No conversations yet."}</p>`;
}

$("historyTabs").addEventListener("click", (e) => {
  const b = e.target.closest("button[data-filter]");
  if (b) { historyFilter = b.dataset.filter; renderHistory(); }
});
$("historySearch").addEventListener("input", renderHistory);
$("historyList").addEventListener("click", (e) => {
  const del = e.target.closest(".del");
  if (!del) return;
  deleteChat(del.closest(".hist").dataset.id);
  renderHistory();
});

// ---------------------------------------------------------------------------
// Settings
// ---------------------------------------------------------------------------
function renderSettings() {
  const input = $("nameInput");
  if (document.activeElement !== input) input.value = readPref("name", "");
  setTheme(document.documentElement.dataset.theme);

  $("modelList").innerHTML = state.models.length
    ? state.models.map((m) => {
      const info = MODEL_INFO[m.id] ?? {};
      const badge = modelBadge(m);
      return `<label class="model-row${m.status === "off" ? " disabled" : ""}">
        <input type="radio" name="defModel" value="${esc(m.id)}" ${m.id === state.selectedModel ? "checked" : ""} ${m.status === "off" ? "disabled" : ""}>
        <span class="mi" style="--tint:${info.tint ?? "#8b5cf6"}">${icon(info.icon ?? "sparkle", 18)}</span>
        <span class="mr-txt"><b>${esc(m.name)}</b><small>${esc(info.title ? `${info.title} — ${info.blurb}` : m.tagline)}</small></span>
        <span class="badge ${badge.cls}">${esc(badge.text)}</span></label>`;
    }).join("")
    : `<p class="empty-sm">Connecting to the Ilma AI server…</p>`;

  const h = state.health;
  const st = $("serverStatus");
  st.className = `status-pill ${h?.status ?? "error"}`;
  st.textContent = !h ? "Offline" : h.status === "ok" ? "Online" : h.status === "loading" ? "Starting" : "Offline";
  $("serverDetail").textContent = h ? `${h.model} · ${h.detail}` : "Can't reach the Ilma AI server.";
}

$("nameInput").addEventListener("input", (e) => { writePref("name", e.target.value.trim()); renderUser(); });
$("modelList").addEventListener("change", (e) => { if (e.target.name === "defModel") chat.selectModel(e.target.value); });
$("clearBtn").onclick = () => {
  if (!state.chats.length || !confirm("Delete all chats and projects on this device? This can't be undone.")) return;
  state.chats = [];
  saveChats();
  renderSettings();
};

// ---------------------------------------------------------------------------
// Search (Ctrl + K)
// ---------------------------------------------------------------------------
const searchInput = $("searchInput");
const searchResults = $("searchResults");

const QUICK = [
  { label: "Start a new chat", hint: "Chat", ic: "chat", go: "#/chat" },
  { label: "Start a new project", hint: "Code", ic: "code", go: "#/code" },
  { label: "Open projects", hint: "Projects", ic: "folder", go: "#/projects" },
  { label: "Settings", hint: "Settings", ic: "settings", go: "#/settings" },
];

function renderSearch() {
  const q = searchInput.value.trim().toLowerCase();
  const actions = QUICK.filter((a) => !q || a.label.toLowerCase().includes(q));
  const chats = state.chats.filter((c) => q && (c.title.toLowerCase().includes(q) || c.messages.some((m) => m.content.toLowerCase().includes(q)))).slice(0, 7);
  const rows = [
    ...chats.map((c) => ({ label: c.title, hint: timeAgo(c.updatedAt), ic: chatIcon(c)[0], go: `#/${modeOf(c)}/${c.id}` })),
    ...actions,
  ];
  searchResults.innerHTML = rows.length
    ? rows.map((r, i) => `<a href="${esc(r.go)}" data-link class="sr${i === 0 ? " hl" : ""}">${icon(r.ic, 17)}<span>${esc(r.label)}</span><small>${esc(r.hint)}</small></a>`).join("")
    : `<p class="empty-sm pad">No results for “${esc(q)}”.</p>`;
  searchResults.hidden = false;
}

searchInput.addEventListener("focus", renderSearch);
searchInput.addEventListener("input", renderSearch);
searchInput.addEventListener("keydown", (e) => {
  const links = [...searchResults.querySelectorAll(".sr")];
  const i = links.findIndex((l) => l.classList.contains("hl"));
  if (e.key === "ArrowDown" || e.key === "ArrowUp") {
    e.preventDefault();
    if (!links.length) return;
    links[i]?.classList.remove("hl");
    const next = (i + (e.key === "ArrowDown" ? 1 : -1) + links.length) % links.length;
    links[next].classList.add("hl");
    links[next].scrollIntoView({ block: "nearest" });
  } else if (e.key === "Enter") {
    e.preventDefault();
    const target = links[Math.max(0, i)];
    if (target) { closeSearch(); navigate(target.getAttribute("href")); }
  } else if (e.key === "Escape") {
    closeSearch();
    searchInput.blur();
  }
});
searchResults.addEventListener("click", () => closeSearch());

function closeSearch() {
  searchResults.hidden = true;
  searchInput.value = "";
}

document.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
    e.preventDefault();
    searchInput.focus();
    searchInput.select();
  }
});
document.addEventListener("click", (e) => {
  if (!e.target.closest(".search")) searchResults.hidden = true;
  if (!e.target.closest(".bell-wrap")) toggleNotif(false);
});

// ---------------------------------------------------------------------------
// Notifications
// ---------------------------------------------------------------------------
function notifications() {
  const out = [];
  const h = state.health;
  if (!h || h.status === "error") out.push({ ic: "x", cls: "off", t: "Server offline", d: "Ilma AI can't reach its model server right now." });
  else if (h.status === "ok") out.push({ ic: "check", cls: "ok", t: "Ilma AI is online", d: `${h.model} is ready to help.` });
  for (const m of state.models) {
    if (m.status === "downloading") out.push({ ic: "download", cls: "dl", t: `${m.name} is getting ready`, d: m.detail });
  }
  out.push({ ic: "sparkle", cls: "info", t: "Everything is free", d: "All models and features are unlocked for you." });
  return out;
}

function renderNotif() {
  const list = notifications();
  $("bellDot").hidden = !list.some((n) => n.cls === "off" || n.cls === "dl");
  $("notifPanel").innerHTML = `<h3>Notifications</h3>` + list.map((n) =>
    `<div class="nt"><span class="nt-ic ${n.cls}">${icon(n.ic, 16)}</span><span><b>${esc(n.t)}</b><small>${esc(n.d)}</small></span></div>`).join("");
}

function toggleNotif(open) {
  $("notifPanel").hidden = !open;
  $("bellBtn").setAttribute("aria-expanded", String(open));
}
$("bellBtn").onclick = (e) => { e.stopPropagation(); renderNotif(); toggleNotif($("notifPanel").hidden); };

// ---------------------------------------------------------------------------
// সার্ভার থেকে মডেল আর অবস্থা
// ---------------------------------------------------------------------------
async function refresh() {
  try {
    const [mr, hr] = await Promise.all([fetch(`${API}/api/models`), fetch(`${API}/api/health`)]);
    const data = await mr.json();
    state.models = data.models;
    state.defaultModel = data.default;
    state.plansEnabled = !!data.plans_enabled;
    state.webEnabled = !!data.web_enabled; // পুরনো সার্ভারে এই ঘর নেই → Web বোতাম লুকানো
    state.health = await hr.json();
    const chosen = state.models.find((m) => m.id === state.selectedModel);
    if (!chosen || chosen.status === "off") state.selectedModel = data.default;
  } catch {
    state.health = null;
  }
  onDataChange();
}

function onDataChange() {
  chat.renderModelPicker();
  renderPlanCard();
  renderNotif();
  const view = document.body.dataset.view;
  if (view === "home") renderHome();
  if (view === "settings") renderSettings();
}

// ---------------------------------------------------------------------------
fillIcons();
$("modeIcChat").innerHTML = `<img src="assets/chat3d.webp" alt="" width="64" height="64">`;
$("modeIcCode").innerHTML = `<img src="assets/code3d.webp" alt="" width="64" height="64">`;
setTheme(readPref("theme", "neo"));
chat.initChat({ onChange: onDataChange, navigate });
renderUser();
renderPlanCard();
route();
refresh();
setInterval(refresh, 30_000);
