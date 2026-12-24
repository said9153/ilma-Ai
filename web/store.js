// Ilma AI — ব্রাউজারে সেভ থাকা ডেটা (চ্যাট, সেটিংস) আর ছোট helper।
// সব localStorage-এ থাকে; storage বন্ধ থাকলেও অ্যাপ চলবে, শুধু সেভ হবে না।

// "codyzen." নামটা ইচ্ছা করে রাখা: বদলালে আগে সেভ করা চ্যাট আর সেটিং হারিয়ে যাবে।
const CHATS_KEY = "codyzen.chats.v1";

export const API = ""; // একই সার্ভার থেকে website চললে খালি রাখুন

export function readPref(key, fallback = null) {
  try {
    const v = localStorage.getItem(`codyzen.${key}`);
    return v === null ? fallback : v;
  } catch {
    return fallback;
  }
}

export function writePref(key, value) {
  try { localStorage.setItem(`codyzen.${key}`, value); } catch { /* storage বন্ধ */ }
}

function loadChats() {
  try { return JSON.parse(localStorage.getItem(CHATS_KEY)) || []; } catch { return []; }
}

export const state = {
  chats: loadChats(),
  models: [],
  defaultModel: null,
  plansEnabled: false,
  health: null,
  selectedModel: readPref("model"),
};

export function saveChats() {
  state.chats.sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0));
  try { localStorage.setItem(CHATS_KEY, JSON.stringify(state.chats.slice(0, 200))); } catch { /* storage বন্ধ */ }
}

export const modeOf = (chat) => (chat?.mode === "code" ? "code" : "chat");
export const findChat = (id) => state.chats.find((c) => c.id === id);

export function newChat(mode, title) {
  const now = Date.now();
  const chat = {
    id: crypto.randomUUID?.() ?? String(now),
    title: title.slice(0, 60),
    mode,
    createdAt: now,
    updatedAt: now,
    messages: [],
  };
  state.chats.unshift(chat);
  return chat;
}

export function deleteChat(id) {
  state.chats = state.chats.filter((c) => c.id !== id);
  saveChats();
}

export function userName() {
  return readPref("name", "") || "Guest";
}

// ---------------------------------------------------------------------------
export function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

export function timeAgo(ts) {
  if (!ts) return "earlier";
  const s = Math.max(0, (Date.now() - ts) / 1000);
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)}m ago`;
  if (s < 86400) return `${Math.floor(s / 3600)}h ago`;
  if (s < 86400 * 7) return `${Math.floor(s / 86400)}d ago`;
  return new Date(ts).toLocaleDateString();
}

export function isToday(ts) {
  if (!ts) return false;
  const d = new Date(ts), n = new Date();
  return d.getFullYear() === n.getFullYear() && d.getMonth() === n.getMonth() && d.getDate() === n.getDate();
}

// সার্ভারের মডেল তালিকার জন্য ইংরেজি পরিচয় (মেনু আর কার্ডে)
export const MODEL_INFO = {
  spark: { icon: "bolt", title: "Fast & Helpful", blurb: "Great for quick answers.", tint: "#3b82f6" },
  flow: { icon: "brain", title: "Smart & Powerful", blurb: "Perfect for deep study.", tint: "#a855f7" },
  summit: { icon: "diamond", title: "Ultra Intelligence", blurb: "For complex problems.", tint: "#22d3ee" },
};
