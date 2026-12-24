"""export ধাপ: gate যাচাই → merge → GGUF → Modelfile → ollama create।

মাঝপথে থামলে আবার চালান: একই adapter আর quant হলে শেষ হওয়া ধাপ বাদ যায় (export/state.json)।
adapter, quant বা মডেলের নাম বদলালে export ফোল্ডার খালি করে নতুন করে, যাতে পুরনো GGUF মিশে না যায়।
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

from finetune.config import Config
from finetune.eval.gate import read_gate
from finetune.export.build import Run, default_run, gguf_name, llama_cpp, merge_adapter, ollama_create, to_gguf, \
    write_modelfile
from finetune.export.gate import allowed_model

log = logging.getLogger("finetune.export")


@dataclass
class ExportReport:
    model_name: str
    final_model: str
    gguf: Path
    size_bytes: int
    sha256: str
    modelfile: Path
    created: bool
    smoke_reply: str | None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _state(out: Path, want: dict) -> dict:
    path = out / "state.json"
    state = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if any(state.get(k) != v for k, v in want.items()):
        if out.exists():
            log.info("export: adapter, quant or model name changed, starting clean in %s", out)
            shutil.rmtree(out)
        state = {**want, "done": []}
    out.mkdir(parents=True, exist_ok=True)
    return state


def _mark(out: Path, state: dict, step: str) -> None:
    if step not in state["done"]:
        state["done"].append(step)
    (out / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")


def _report(cfg: Config, r: ExportReport, gate) -> str:
    name = r.model_name
    lines = [f"# Ilma export: {name}", "",
             f"- final model: {r.final_model} (gate passed: average {gate.final_avg:.1f} vs base {gate.base_avg:.1f}, "
             f"fingerprint {gate.fingerprint})",
             f"- GGUF: `{r.gguf.name}` ({cfg.export.quant}), {r.size_bytes / 1e9:.2f} GB",
             f"- sha256: `{r.sha256}`",
             f"- Ollama model on this machine: {'created' if r.created else 'not created (ollama not found or create: false)'}"]
    if r.smoke_reply is not None:
        lines += ["", "Smoke prompt reply:", "", "```", r.smoke_reply[:2000], "```"]
    lines += ["", "## VPS-এ নেওয়া", "",
              "VPS-এ Ollama চলে docker compose-এর `ollama` container-এ, তাই মডেলটা সেই container-এর ভেতরে বানাতে হবে।", "",
              f"1. এই ফোল্ডারের `{r.gguf.name}` আর `Modelfile` VPS-এ এক ফোল্ডারে কপি করুন (যেমন `scp -r`), "
              f"তারপর `sha256sum {r.gguf.name}` মিলিয়ে নিন।",
              "2. repo-র ফোল্ডার থেকে (`<ফোল্ডার>` = যেখানে কপি করলেন):", "", "   ```bash",
              "   docker compose cp <ফোল্ডার> ollama:/tmp/ilma",
              f"   docker compose exec ollama ollama create {name} -f /tmp/ilma/Modelfile",
              "   docker compose exec ollama rm -rf /tmp/ilma", "   ```",
              f"3. repo-র `.env`-এ `SPARK_BASE={name}` বসান।",
              "4. `docker compose up -d` দিয়ে server আবার চালু করুন।"]
    return "\n".join(lines) + "\n"


def run_export(cfg: Config, run: Run = default_run) -> ExportReport:
    final, adapter = allowed_model(cfg)
    gate = read_gate(cfg)
    out = cfg.work_dir / "export"
    state = _state(out, {"fingerprint": gate.fingerprint, "quant": cfg.export.quant,
                         "model_name": cfg.export.model_name})
    gguf, merged = out / gguf_name(cfg), out / "merged"

    if not ("gguf" in state["done"] and gguf.exists()):
        llama_cpp(cfg)  # merge-এর (ধীর) আগেই, llama.cpp না থাকলে তাড়াতাড়ি থামে
        if not ("merge" in state["done"] and (merged / "config.json").exists()):
            log.info("export: merging %s into %s", adapter, cfg.base_model)
            merge_adapter(cfg, adapter, merged)
            _mark(out, state, "merge")
        log.info("export: converting to GGUF (%s)", cfg.export.quant)
        gguf = to_gguf(cfg, merged, out, run)
        _mark(out, state, "gguf")
    if not cfg.export.keep_merged and merged.exists():
        shutil.rmtree(merged)

    modelfile = write_modelfile(cfg, gguf, out)
    reply = ollama_create(cfg, modelfile, run) if cfg.export.create else None
    report = ExportReport(cfg.export.model_name, final, gguf, gguf.stat().st_size, _sha256(gguf), modelfile,
                          reply is not None, reply or None)
    (out / "export.json").write_text(json.dumps({k: str(v) if isinstance(v, Path) else v
                                                 for k, v in asdict(report).items()}, indent=2), encoding="utf-8")
    (out / "report.md").write_text(_report(cfg, report, gate), encoding="utf-8")
    return report
