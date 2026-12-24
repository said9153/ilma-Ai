import { test } from "node:test";
import assert from "node:assert/strict";
import { applyEvent, linkCitations, renderSources, renderExtras } from "../stream.js";

test("applyEvent accumulates thinking, answer, sources, status and model", () => {
  const r = { role: "assistant", content: "" };
  for (const ev of [
    { model: "Ilma Flow", mode: "chat" },
    { status: { kind: "search", text: "react 20" } },
    { status: { kind: "read", text: "react.dev" } },
    { sources: [{ n: 1, title: "React", url: "https://react.dev/" }] },
    { thinking: "hmm " }, { thinking: "ok" },
    { delta: "Use " }, { delta: "hooks [1]" },
    { done: true },
  ]) applyEvent(r, ev);
  assert.equal(r.model, "Ilma Flow");
  assert.equal(r.thinking, "hmm ok");
  assert.equal(r.content, "Use hooks [1]");
  assert.deepEqual(r.sources, [{ n: 1, title: "React", url: "https://react.dev/" }]);
  assert.deepEqual(r.status, { kind: "read", text: "react.dev" });
});

test("applyEvent throws on error lines", () => {
  assert.throws(() => applyEvent({ content: "" }, { error: "boom" }), /boom/);
});

test("linkCitations links known numbers only and escapes the url", () => {
  const sources = [{ n: 1, title: "A", url: 'https://a.com/?q="x"' }];
  const html = linkCitations("see [1] and [9]", sources);
  assert.match(html, /<a class="cite" href="https:\/\/a\.com\/\?q=&quot;x&quot;" target="_blank" rel="noopener noreferrer">\[1\]<\/a>/);
  assert.match(html, /\[9\]/);
  assert.doesNotMatch(html, /\[9\]<\/a>/);
});

test("linkCitations does not touch code blocks", () => {
  const sources = [{ n: 1, title: "A", url: "https://a.com/" }];
  const html = linkCitations('<pre><code>arr[1]</code></pre> text [1]', sources);
  assert.match(html, /<code>arr\[1\]<\/code>/);
  assert.match(html, /text <a class="cite"/);
});

test("renderSources escapes titles and only allows http(s) links", () => {
  const html = renderSources([
    { n: 1, title: "<b>A</b>", url: "https://a.com/" },
    { n: 2, title: "bad", url: "javascript:alert(1)" },
  ]);
  assert.match(html, /&lt;b&gt;A&lt;\/b&gt;/);
  assert.doesNotMatch(html, /javascript:/);
});

test("old saved replies render without thinking or sources", () => {
  const { before, after } = renderExtras({ role: "assistant", content: "hi" }, false);
  assert.equal(before, "");
  assert.equal(after, "");
});

test("thinking box is open while the answer has not started", () => {
  const { before } = renderExtras({ content: "", thinking: "step 1", status: { kind: "search", text: "q" } }, true);
  assert.match(before, /<details class="thinking" open>/);
  assert.match(before, /step 1/);
  assert.match(before, /class="status"/);
  const done = renderExtras({ content: "answer", thinking: "step 1" }, false);
  assert.doesNotMatch(done.before, /open>/);
  assert.doesNotMatch(done.before, /class="status"/);
});

test("a malformed source url does not break rendering", () => {
  const html = renderSources([{ n: 1, title: "x", url: "https://bad host/" }]);
  assert.match(html, /<li>/);
});
