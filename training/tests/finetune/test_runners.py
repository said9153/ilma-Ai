from finetune.sandbox.runners import RUNNERS, image_ref, runner_for

LANGS = {"python", "javascript", "typescript", "java", "c", "c++", "c#", "go", "rust", "php", "ruby",
         "shell", "perl", "r", "julia", "swift", "dart"}


def test_seventeen_languages():
    assert set(RUNNERS) == LANGS
    assert all(r.language == k for k, r in RUNNERS.items())


def test_runner_for_aliases():
    assert runner_for("cpp").language == "c++"
    assert runner_for("C++").language == "c++"
    assert runner_for("csharp").language == "c#"
    assert runner_for("bash").language == "shell"
    assert runner_for("golang").language == "go"
    assert runner_for("kotlin") is None
    assert runner_for(None) is None


def test_image_ref():
    assert image_ref(RUNNERS["python"], "public.ecr.aws/docker/library") == \
        "public.ecr.aws/docker/library/python:3.12-slim"
    assert image_ref(RUNNERS["c#"], "public.ecr.aws/docker/library") == "mcr.microsoft.com/dotnet/sdk:8.0"
    assert image_ref(RUNNERS["go"], "docker.io/library/") == "docker.io/library/golang:1.23"


def test_every_runner_runs_its_harness_files():
    from finetune.sandbox.harness import assemble
    for r in RUNNERS.values():
        files = assemble(r.language, "x", "y")
        assert any(name in r.command for name in files) or "*." in r.command or "go test" in r.command, r.language


def test_home_is_writable_tmp():
    for r in RUNNERS.values():
        assert r.env["HOME"] == "/tmp/work", r.language


def test_julia_keeps_bundled_depots():
    # শেষের ':' মানে Julia-র নিজের depot (আগে থেকে compile করা stdlib) বাদ যায় না
    assert RUNNERS["julia"].env["JULIA_DEPOT_PATH"] == "/tmp/work/.julia:"
