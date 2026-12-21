"""প্রতিটা programming language কোন Docker image-এ, কোন ফাইলে, কোন command-এ চলে।

সব image Docker-এর official library থেকে (C# শুধু Microsoft-এর নিজের registry থেকে)।
Kotlin, Scala, Lua-র official image নেই, তাই এখনো নেই; পরে runner যোগ করলেই চলবে।
command চলে /tmp/work-এ, যেখানে প্রোগ্রামের ফাইল কপি করা থাকে।
"""

from __future__ import annotations

from dataclasses import dataclass, field

from finetune.data.languages import canonical

WORK = "/tmp/work"


@dataclass(frozen=True)
class Runner:
    language: str
    image: str
    filename: str
    command: str
    extra_s: int = 0  # compile বা চালু হতে বেশি সময় লাগলে timeout-এর সাথে যোগ হয়
    env: dict[str, str] = field(default_factory=dict)


def _r(language: str, image: str, filename: str, command: str, extra_s: int = 0, **env: str) -> Runner:
    return Runner(language, image, filename, command, extra_s, {"HOME": WORK, **env})


RUNNERS: dict[str, Runner] = {r.language: r for r in (
    _r("python", "python:3.12-slim", "main.py", "python3 main.py"),
    _r("javascript", "node:22-slim", "main.js", "node main.js"),
    _r("typescript", "node:22-slim", "main.ts", "node --experimental-transform-types --no-warnings main.ts", 2),
    _r("java", "eclipse-temurin:21-jdk", "Main.java", "java Main.java", 15),
    _r("c", "gcc:14", "main.c", "gcc -O2 -o main main.c -lm && ./main", 10),
    _r("c++", "gcc:14", "main.cpp", "g++ -O2 -std=c++17 -o main main.cpp && ./main", 10),
    _r("c#", "mcr.microsoft.com/dotnet/sdk:8.0", "Program.cs",
       "dotnet new console -o p --force >/dev/null && cp Program.cs p/ && dotnet run --project p", 45,
       DOTNET_CLI_TELEMETRY_OPTOUT="1", DOTNET_NOLOGO="1", DOTNET_SKIP_FIRST_TIME_EXPERIENCE="1"),
    _r("go", "golang:1.23", "main.go", "go run main.go", 15,
       GOCACHE=f"{WORK}/.gocache", GOPATH=f"{WORK}/go", GOFLAGS="-mod=mod"),
    _r("rust", "rust:1.83-slim", "main.rs", "rustc -O -o main main.rs && ./main", 20),
    _r("php", "php:8.3-cli", "main.php", "php main.php"),
    _r("ruby", "ruby:3.3-slim", "main.rb", "ruby main.rb"),
    _r("shell", "bash:5.2", "main.sh", "bash main.sh"),
    _r("perl", "perl:5.40-slim", "main.pl", "perl main.pl"),
    _r("r", "r-base:4.4.2", "main.r", "Rscript main.r", 5),
    _r("julia", "julia:1.11", "main.jl", "julia main.jl", 20, JULIA_DEPOT_PATH=f"{WORK}/.julia:"),  # শেষের ":" = Julia-র নিজের depot-ও থাকে
    _r("swift", "swift:6.0", "main.swift", "swiftc -O -o main main.swift && ./main", 30),
    _r("dart", "dart:3.5", "main.dart", "dart run main.dart", 10),
)}


def runner_for(language: str | None) -> Runner | None:
    name = canonical(language) if language else None
    return RUNNERS.get(name) if name else None


def image_ref(runner: Runner, registry: str) -> str:
    """registry-র ভেতরের নাম হলে registry যোগ হয়; নিজের registry-সহ নাম (যেমন mcr.microsoft.com/...) যেমন আছে তেমন।"""
    first = runner.image.split("/")[0]
    if "/" in runner.image and "." in first:
        return runner.image
    return f"{registry.rstrip('/')}/{runner.image}"
