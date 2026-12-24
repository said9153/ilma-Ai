// উত্তরের stream-এর লাইনগুলো একটা reply-তে জমা করা, আর Web/Think-এর অংশ দেখানো।
// DOM ছাড়া, তাই node --test দিয়ে পরীক্ষা করা যায়।
import { esc } from "./store.js";

export function applyEvent(reply, ev) {
  if (ev.error) throw new Error(ev.error);
  if (ev.model) reply.model = ev.model;
  if (ev.status) reply.status = ev.status;
  if (ev.sources) reply.sources = ev.sources;
  if (ev.thinking) reply.thinking = (reply.thinking ?? "") + ev.thinking;
  if (ev.delta) reply.content += ev.delta;
  return reply;
}

const safeUrl = (url) => (/^https?:\/\//i.test(url ?? "") ? url : null);

// উত্তরের [n] চিহ্নকে উৎসের link বানানো — শুধু আসল উৎসের নম্বর, code-এর ভেতরে না
export function linkCitations(html, sources) {
  if (!sources?.length) return html;
  const byN = new Map(sources.map((s) => [String(s.n), safeUrl(s.url)]));
  return html
    .split(/(<pre[\s\S]*?<\/pre>|<code>[\s\S]*?<\/code>|<[^>]+>)/)
    .map((part, i) => (i % 2 ? part : part.replace(/\[(\d{1,2})\]/g, (m, n) => {
      const url = byN.get(n);
      return url ? `<a class="cite" href="${esc(url)}" target="_blank" rel="noopener noreferrer">[${n}]</a>` : m;
    })))
    .join("");
}

export function renderSources(sources) {
  if (!sources?.length) return "";
  const items = sources.map((s) => {
    let url = safeUrl(s.url);
    let host = "";
    try { host = url ? new URL(url).hostname : ""; } catch { url = null; }
    const title = esc(s.title || host);
    return url
      ? `<li><span class="n">${s.n}</span><a href="${esc(url)}" target="_blank" rel="noopener noreferrer">${title}</a><span class="host">${esc(host)}</span></li>`
      : `<li><span class="n">${s.n}</span>${title}</li>`;
  });
  return `<div class="sources"><div class="sources-head">Sources</div><ol>${items.join("")}</ol></div>`;
}

const STATUS_ICON = { plan: "🧭", search: "🔎", read: "📄", note: "ℹ️" };

// উত্তরের আগে (অগ্রগতি, ভাবনা) আর পরে (উৎস) কী দেখাবে
export function renderExtras(reply, streaming) {
  let before = "";
  if (streaming && reply.status && !reply.content) {
    const s = reply.status;
    before += `<div class="status">${STATUS_ICON[s.kind] ?? "•"} ${esc(s.text)}</div>`;
  }
  if (reply.thinking) {
    const open = streaming && !reply.content ? " open" : "";
    before += `<details class="thinking"${open}><summary>🧠 Thinking</summary><div class="thinking-body">${esc(reply.thinking)}</div></details>`;
  }
  return { before, after: renderSources(reply.sources) };
}
