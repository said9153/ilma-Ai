"""release gate: শেষ মডেল (DPO, না থাকলে SFT) কি base-এর চেয়ে ভালো, আর কোনো সারি বেশি খারাপ হলো না তো?

নিয়ম (সব সংখ্যা config-এর eval.gate-এ):
- দুই মডেলেই মাপা benchmark সারিগুলোর গড় base-এর চেয়ে min_avg_gain-এর বেশি হতে হবে (bangla গড়ে নেই)।
- base যে benchmark সারিতে একটাও pass করেনি তা গোনা হয় না (সম্ভবত image ভাঙা), report-এ সতর্কতা।
- কোনো সারি max_drop_points-এর বেশি নামতে পারবে না।
- min_loss_rows-এর বেশি val সারি আছে এমন কোনো ভাষার loss max_loss_increase-এর বেশি বাড়তে পারবে না।
ফলাফল eval/gate.json-এ; plan 6-এর export এটা পড়ে মানে।
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

from finetune.config import Config, GateConfig
from finetune.eval.passk import RowScore

BASE = "base"
BANGLA = "bangla"


@dataclass
class GateResult:
    passed: bool
    final_model: str
    base_avg: float
    final_avg: float
    reasons: list[str] = field(default_factory=list)
    fingerprint: str = ""
    warnings: list[str] = field(default_factory=list)  # শেষ মডেলের (adapter + সেটিং) hash; export মিলিয়ে দেখে এই মডেলটাই মাপা হয়েছিল কি না


def decide(scores: dict[str, dict[str, RowScore]], losses: dict[str, dict[str, tuple[float, int]]],
           gate: GateConfig, final_model: str) -> GateResult:
    base, final = scores.get(BASE, {}), scores.get(final_model, {})
    both = sorted(r for r in base if r in final and base[r].measured and final[r].measured)
    warnings = [f"{r}: base passed 0 of {base[r].total}; the image or harness for this language may be broken, "
                f"row not counted" for r in both if r != BANGLA and base[r].passed == 0]
    rows = [r for r in both if r == BANGLA or base[r].passed > 0]
    if not rows:
        return GateResult(False, final_model, 0.0, 0.0, ["nothing measured"], warnings=warnings)

    # গড় শুধু benchmark সারির: bangla-র বড় লাফ (base প্রায় ইংরেজিতে বলে) code খারাপ হওয়া ঢাকতে পারবে না;
    # তবে bangla-ও "বেশি নামা চলবে না" নিয়মে আছে। শুধু bangla মাপা হলে গড় সেটাই।
    avg_rows = [r for r in rows if r != BANGLA] or rows
    base_avg = sum(base[r].score for r in avg_rows) / len(avg_rows)
    final_avg = sum(final[r].score for r in avg_rows) / len(avg_rows)
    reasons = []
    if not final_avg - base_avg > gate.min_avg_gain:
        reasons.append(f"average {final_avg:.1f} vs base {base_avg:.1f}: gain must be more than "
                       f"{gate.min_avg_gain:.1f} points")
    for r in rows:
        drop = base[r].score - final[r].score
        if drop > gate.max_drop_points:
            reasons.append(f"{r}: {final[r].score:.1f} vs base {base[r].score:.1f} "
                           f"(dropped {drop:.1f} points, limit {gate.max_drop_points:.1f})")
    base_loss, final_loss = losses.get(BASE, {}), losses.get(final_model, {})
    for lang in sorted(set(base_loss) & set(final_loss)):
        (b, n), (f, _) = base_loss[lang], final_loss[lang]
        if n >= gate.min_loss_rows and f - b > gate.max_loss_increase:
            reasons.append(f"{lang} loss: {f:.4f} vs base {b:.4f} (rose {f - b:.4f}, limit {gate.max_loss_increase})")
    return GateResult(not reasons, final_model, base_avg, final_avg, reasons, warnings=warnings)


def _cell(s: RowScore | None) -> str:
    if s is None or not s.measured:
        return "—"
    return f"{s.score:.1f} ({s.passed}/{s.total})"


def _report(scores, losses, result: GateResult, extra: dict) -> str:
    models = [m for m in ("base", "sft", "dpo") if m in scores]
    final = result.final_model
    lines = ["# Ilma eval report", "",
             f"## Gate: {'PASSED' if result.passed else 'FAILED'}", "",
             f"- final model: {final}",
             f"- average over measured benchmark rows (bangla only checked for drops): "
             f"{result.final_avg:.1f} (base {result.base_avg:.1f})"]
    lines += [f"- {r}" for r in result.reasons]
    lines += [f"- warning: {w}" for w in result.warnings]

    all_rows = sorted({r for m in models for r in scores[m]})
    measured = [r for r in all_rows if any(scores[m].get(r) and scores[m][r].measured for m in models)]
    lines += ["", "## Scores (pass@1, %)", "", "| row | " + " | ".join(models) + f" | Δ {final} vs base |",
              "|---|" + "---|" * (len(models) + 1)]
    for r in measured:
        b, f = scores.get(BASE, {}).get(r), scores.get(final, {}).get(r)
        delta = f"{f.score - b.score:+.1f}" if b and f and b.measured and f.measured else "—"
        lines.append(f"| {r} | " + " | ".join(_cell(scores[m].get(r)) for m in models) + f" | {delta} |")

    unmeasured = [r for r in all_rows if r not in measured]
    lines += ["", "## Not measured", "", "No runner for the language, too few problems, or no set:", ""]
    lines += [f"- {r}" for r in unmeasured] or ["- (none)"]

    loss_models = [m for m in ("base", "sft", "dpo") if m in losses]
    langs = sorted({lang for m in loss_models for lang in losses[m]})
    lines += ["", "## Held-out loss (answer tokens, nats)", ""]
    if langs:
        lines += ["| language | rows | " + " | ".join(loss_models) + " |", "|---|---|" + "---|" * len(loss_models)]
        for lang in langs:
            rows = max(losses[m][lang][1] for m in loss_models if lang in losses[m])
            cells = [f"{losses[m][lang][0]:.4f}" if lang in losses[m] else "—" for m in loss_models]
            lines.append(f"| {lang} | {rows} | " + " | ".join(cells) + " |")
    else:
        lines.append("- (no validation rows)")

    bangla = extra.get("bangla") or {}
    lines += ["", "## Bangla set", ""]
    if bangla:
        keys = sorted({k for counts in bangla.values() for k in counts})
        lines += ["| model | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
        for m, counts in bangla.items():
            lines.append(f"| {m} | " + " | ".join(str(counts.get(k, "—")) for k in keys) + " |")
    else:
        lines.append("- (not run)")
    return "\n".join(lines) + "\n"


def write_report(cfg: Config, scores: dict[str, dict[str, RowScore]], losses: dict[str, dict[str, tuple[float, int]]],
                 gate_result: GateResult, extra: dict) -> None:
    out = cfg.work_dir / "eval"
    out.mkdir(parents=True, exist_ok=True)
    (out / "scores.json").write_text(json.dumps(
        {m: {r: asdict(s) for r, s in rows.items()} for m, rows in scores.items()}, indent=2), encoding="utf-8")
    (out / "gate.json").write_text(json.dumps(asdict(gate_result), indent=2), encoding="utf-8")
    (out / "report.md").write_text(_report(scores, losses, gate_result, extra), encoding="utf-8")


def read_gate(cfg: Config) -> GateResult | None:
    path = cfg.work_dir / "eval" / "gate.json"
    if not path.exists():
        return None
    return GateResult(**json.loads(path.read_text(encoding="utf-8")))
