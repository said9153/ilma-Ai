"""মডেলের লেখা থেকে <think>…</think> অংশ আলাদা করা (যেসব মডেলের নিজের thinking নেই)।

stream-এর টুকরোয় ট্যাগ মাঝখানে ভেঙে এলেও ঠিক থাকে। <think> শুধু উত্তরের একদম শুরুতে
(ফাঁকা জায়গার পরে) চেনা হয়; অন্য কোথাও থাকলে সেটা উত্তরেরই অংশ।
"""

OPEN, CLOSE = "<think>", "</think>"


def _partial_suffix(text: str, tag: str) -> int:
    """text-এর শেষে tag-এর শুরুর কতটুকু আছে (পরের টুকরোর জন্য রেখে দিতে হবে)।"""
    for n in range(min(len(tag) - 1, len(text)), 0, -1):
        if text.endswith(tag[:n]):
            return n
    return 0


class ThinkSplitter:
    def __init__(self):
        self._state = "start"  # start → think → answer, অথবা start → answer
        self._buf = ""
        self._thought = ""
        self._answered = False
        self._trim = False     # </think>-এর পরের ফাঁকা জায়গা বাদ

    def feed(self, text: str) -> list[tuple[str, str]]:
        self._buf += text
        out: list[tuple[str, str]] = []
        if self._state == "start":
            head = self._buf.lstrip()
            if head.startswith(OPEN):
                self._state, self._buf = "think", head[len(OPEN):]
            elif OPEN.startswith(head):
                return out  # এখনো বোঝা যাচ্ছে না
            else:
                self._state = "answer"
        if self._state == "think":
            end = self._buf.find(CLOSE)
            if end == -1:
                keep = _partial_suffix(self._buf, CLOSE)
                self._think(out, self._buf[: len(self._buf) - keep])
                self._buf = self._buf[len(self._buf) - keep:]
                return out
            self._think(out, self._buf[:end])
            self._state, self._buf, self._trim = "answer", self._buf[end + len(CLOSE):], True
        if self._state == "answer":
            text, self._buf = self._buf, ""
            if self._trim:
                text = text.lstrip()
                self._trim = not text
            self._answer(out, text)
        return out

    def flush(self) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        text, self._buf = self._buf, ""
        if self._state == "think":
            self._think(out, text)
            if not self._answered:  # ট্যাগ বন্ধ হয়নি: ভাবনাটাই উত্তর হিসেবেও দেখানো
                self._answer(out, self._thought.strip())
        else:
            self._answer(out, text)
            if not self._answered and self._thought.strip():  # ভাবনার পরে উত্তর খালি
                self._answer(out, self._thought.strip())
        return out

    def _think(self, out, text):
        if text:
            self._thought += text
            out.append(("thinking", text))

    def _answer(self, out, text):
        if text:
            self._answered = True
            out.append(("delta", text))
