from server.thinking import ThinkSplitter


def run(*chunks):
    s = ThinkSplitter()
    out = []
    for c in chunks:
        out += s.feed(c)
    out += s.flush()
    assert all(text for _, text in out)
    join = lambda kind: "".join(t for k, t in out if k == kind)  # noqa: E731
    return join("thinking"), join("delta"), out


def test_splits_think_block():
    assert run("<think>a b</think>answer")[:2] == ("a b", "answer")


def test_tags_split_across_chunks():
    assert run("<thi", "nk>x</th", "ink>y")[:2] == ("x", "y")


def test_no_tag_is_all_answer():
    assert run("hello <b>")[:2] == ("", "hello <b>")


def test_answer_starting_like_a_tag_is_kept():
    assert run("<", "th", "e end")[:2] == ("", "<the end")


def test_unclosed_think_flushes_as_answer_when_nothing_else():
    _, _, out = run("<think>only")
    assert ("thinking", "only") in out and ("delta", "only") in out


def test_leading_whitespace_before_think_ok():
    assert run("\n <think>t</think>a")[:2] == ("t", "a")


def test_answer_streams_before_end():
    s = ThinkSplitter()
    assert s.feed("<think>t</think>ab") == [("thinking", "t"), ("delta", "ab")]


def test_closed_think_with_no_answer_uses_thought():
    _, answer, _ = run("<think>plan it</think>", "  ")
    assert answer == "plan it"
