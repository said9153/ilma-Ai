"""এক command-এ সব ধাপ:  python -m finetune <ধাপ> --config finetune/configs/spark.yaml"""

from __future__ import annotations

import argparse
import logging
import sys

STAGES = ("data", "bangla", "sft", "problems", "sample", "execute", "dpo", "eval", "export")


class _Stderr(logging.Handler):
    """finetune-এর log বার্তা stderr-এ, যাতে CLI ব্যবহারকারী দেখে (যেমন --resume কী করল)।"""

    def emit(self, record: logging.LogRecord) -> None:
        print(self.format(record), file=sys.stderr)


def _show_logs() -> None:
    logger = logging.getLogger("finetune")
    if not any(isinstance(h, _Stderr) for h in logger.handlers):
        logger.addHandler(_Stderr())
    logger.setLevel(logging.INFO)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m finetune", description="Ilma AI fine-tune pipeline")
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--config", required=True, help="YAML config ফাইল")
    parser.add_argument("--resume", action="store_true", help="sft/dpo: শেষ checkpoint থেকে আবার শুরু")
    args = parser.parse_args(argv)
    _show_logs()

    if args.stage == "bangla":
        return _bangla(args.config)
    if args.stage == "sft":
        return _sft(args.config, args.resume)
    if args.stage == "execute":
        return _execute(args.config)
    if args.stage == "problems":
        return _problems(args.config)
    if args.stage == "sample":
        return _sample(args.config)
    if args.stage == "dpo":
        return _dpo(args.config, args.resume)
    if args.stage == "eval":
        return _eval(args.config)
    if args.stage == "export":
        return _export(args.config)

    from finetune.config import ConfigError, load_config
    from finetune.data import pipeline
    from finetune.data.license import LicenseError

    try:
        cfg = load_config(args.config)
        report = pipeline.run_data(cfg, loader=pipeline.hf_loader, fetch_license=pipeline.hf_fetch_license)
    except (ConfigError, LicenseError, pipeline.EmptyStageError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    for key, value in report.counts.items():
        print(f"{key:>18}: {value}")
    print(f"{'train':>18}: {report.train}\n{'val':>18}: {report.val}")
    print(f"report: {cfg.work_dir / 'data' / 'report.md'}")
    return 0


def _bangla(config: str) -> int:
    from finetune.bangla import stage
    from finetune.config import ConfigError, load_config
    from finetune.data.pipeline import EmptyStageError

    try:
        cfg = load_config(config)
        report = stage.run_bangla(cfg, stage.vllm_generate(cfg))
    except ImportError as e:
        print(f"error: vllm is not installed (GPU machine only): pip install -r finetune/requirements-train.txt ({e})",
              file=sys.stderr)
        return 1
    except (ConfigError, EmptyStageError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for key, value in vars(report).items():
        print(f"{key:>14}: {value}")
    print(f"review: {cfg.work_dir / 'bangla' / 'review.md'}")
    return 0


def _sft(config: str, resume: bool) -> int:
    from finetune.config import ConfigError, load_config
    from finetune.data.pipeline import EmptyStageError

    try:
        from finetune.sft.train import RunStateError, run_sft
        cfg = load_config(config)
        report = run_sft(cfg, resume=resume)
    except ImportError as e:
        print(f"error: training libraries missing: pip install -r finetune/requirements-train.txt ({e})",
              file=sys.stderr)
        return 1
    except (ConfigError, EmptyStageError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except RunStateError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for key, value in vars(report).items():
        if key != "adapter":
            print(f"{key:>14}: {value}")
    print(f"adapter: {report.adapter}")
    return 0


def _dpo(config: str, resume: bool) -> int:
    from finetune.config import ConfigError, load_config
    from finetune.data.pipeline import EmptyStageError

    try:
        from finetune.dpo.train import run_dpo
        from finetune.sft.train import RunStateError
        cfg = load_config(config)
        report = run_dpo(cfg, resume=resume)
    except ImportError as e:
        print(f"error: training libraries missing: pip install -r finetune/requirements-train.txt ({e})",
              file=sys.stderr)
        return 1
    except (ConfigError, EmptyStageError, RunStateError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for key, value in vars(report).items():
        if key != "adapter":
            print(f"{key:>16}: {value}")
    print(f"adapter: {report.adapter}")
    return 0


def _docker_ready(cfg, languages) -> bool:
    """Docker চলছে আর দরকারি image নামানো আছে কি না; না থাকলে কারণ লিখে False।"""
    from finetune.sandbox import backend
    from finetune.sandbox.runners import image_ref, runner_for

    if cfg.sandbox.backend != "docker":
        return True
    problem = backend.docker_available()
    if problem:
        print(f"error: docker is not available: {problem}", file=sys.stderr)
        return False
    refs = sorted({image_ref(r, cfg.sandbox.registry) for r in map(runner_for, languages) if r is not None})
    missing = backend.missing_images(refs)
    if missing:
        print("error: these Docker images are not pulled yet: " + ", ".join(missing), file=sys.stderr)
        print("pull them first, e.g.: " + " && ".join(f"docker pull {m}" for m in missing), file=sys.stderr)
        return False
    return True


def _problems(config: str) -> int:
    from finetune.config import ConfigError, load_config
    from finetune.data.license import LicenseError
    from finetune.data.pipeline import EmptyStageError
    from finetune.data.sources import hf_fetch_license, hf_loader
    from finetune.execute.stage import make_backend
    from finetune.problems.stage import run_problems

    try:
        cfg = load_config(config)
        pc = cfg.problems
        if not _docker_ready(cfg, ["python", *pc.languages]):
            return 1
        backend = make_backend(cfg)
        if pc.engine == "vllm":
            from finetune.generate import vllm_chat
            generate = vllm_chat(pc.model, adapter=None, lora_rank=8, temperature=0.2, top_p=0.95,
                                 max_tokens=pc.max_tokens, tensor_parallel_size=pc.tensor_parallel_size,
                                 max_model_len=pc.max_model_len, gpu_memory_utilization=pc.gpu_memory_utilization,
                                 seed=pc.seed)
        else:
            from finetune.generate import hf_chat
            generate = hf_chat(pc.model, adapter=None, temperature=0.2, top_p=0.95, max_tokens=pc.max_tokens,
                               seed=pc.seed)
        report = run_problems(cfg, hf_loader, hf_fetch_license, backend, generate)
    except ImportError as e:
        print(f"error: libraries missing (vllm needs a GPU machine): pip install -r finetune/requirements-train.txt ({e})",
              file=sys.stderr)
        return 1
    except (ConfigError, LicenseError, EmptyStageError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if report.python:
        print(f"{'python':>12}: {report.python.kept} kept of {report.python.loaded} loaded")
    for lang, kept in report.translated.items():
        rejected = sum(report.rejected.get(lang, {}).values())
        print(f"{lang:>12}: {kept} kept, {rejected} rejected")
    print(f"report: {cfg.work_dir / 'problems' / 'report.md'}")
    return 0


def _sample(config: str) -> int:
    from finetune.config import ConfigError, load_config
    from finetune.data.pipeline import EmptyStageError
    from finetune.sample.stage import adapter_path, run_sample

    try:
        cfg = load_config(config)
        sc = cfg.sample
        if not (cfg.work_dir / "problems" / "problems.jsonl").exists():
            raise EmptyStageError(f"run the problems stage first: {cfg.work_dir / 'problems' / 'problems.jsonl'} not found")
        adapter = adapter_path(cfg)  # মডেল নামানোর আগেই
        if sc.engine == "vllm":
            from finetune.generate import vllm_chat
            generate = vllm_chat(cfg.base_model, adapter=adapter, lora_rank=cfg.sft.lora_r, temperature=sc.temperature,
                                 top_p=sc.top_p, max_tokens=sc.max_tokens, tensor_parallel_size=sc.tensor_parallel_size,
                                 max_model_len=sc.max_model_len, gpu_memory_utilization=sc.gpu_memory_utilization,
                                 seed=sc.seed)
        else:
            from finetune.generate import hf_chat
            generate = hf_chat(cfg.base_model, adapter=adapter, temperature=sc.temperature, top_p=sc.top_p,
                               max_tokens=sc.max_tokens, seed=sc.seed)
        report = run_sample(cfg, generate)
    except ImportError as e:
        print(f"error: libraries missing (vllm needs a GPU machine): pip install -r finetune/requirements-train.txt ({e})",
              file=sys.stderr)
        return 1
    except (ConfigError, EmptyStageError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for key, value in vars(report).items():
        print(f"{key:>12}: {value}")
    print(f"samples: {cfg.work_dir / 'sample' / 'samples.jsonl'}")
    return 0


def _execute(config: str) -> int:
    from finetune.config import ConfigError, load_config
    from finetune.data.pipeline import EmptyStageError
    from finetune.execute import stage
    from finetune.execute.stage import STATUSES

    try:
        cfg = load_config(config)
        if not _docker_ready(cfg, stage.languages_needed(cfg)):
            return 1
        report = stage.run_execute(cfg, stage.make_backend(cfg))
    except (ConfigError, EmptyStageError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"{'language':>12} " + " ".join(f"{s:>11}" for s in STATUSES))
    for lang, counts in report.by_language.items():
        print(f"{lang:>12} " + " ".join(f"{counts.get(s, 0):>11}" for s in STATUSES))
    print(f"samples: {report.total} (already done before this run: {report.done_before})")
    print(f"report: {cfg.work_dir / 'execute' / 'report.md'}")
    return 0


def _eval(config: str) -> int:
    from finetune.config import ConfigError, load_config
    from finetune.data import sources
    from finetune.data.pipeline import EmptyStageError
    from finetune.eval import stage
    from finetune.execute.stage import make_backend
    from finetune.sandbox.runners import runner_for

    try:
        cfg = load_config(config)
        ec = cfg.eval
        adapters = stage.eval_adapters(cfg)
        final = stage.final_model(adapters)  # মডেল নামানোর আগেই
        from finetune.eval.bangla import load_bangla_set
        bangla_langs = [q.language for q in load_bangla_set(ec.bangla_set) if q.tests] if ec.bangla_set else []
        bench_langs = [lang for b in ec.benchmarks for lang in _bench_languages(b)]
        if not _docker_ready(cfg, sorted({lang for lang in bench_langs + bangla_langs if runner_for(lang)})):
            return 1
        backend = make_backend(cfg)

        def generators():
            if ec.engine == "vllm":
                from finetune.generate import vllm_multi
                return vllm_multi(cfg.base_model, adapters=adapters, lora_rank=cfg.sft.lora_r,
                                  max_tokens=ec.max_tokens, tensor_parallel_size=ec.tensor_parallel_size,
                                  max_model_len=ec.max_model_len, gpu_memory_utilization=ec.gpu_memory_utilization,
                                  seed=ec.seed)
            from finetune.generate import hf_chat
            return {name: hf_chat(cfg.base_model, adapter=path, temperature=0.0, top_p=1.0,
                                  max_tokens=ec.max_tokens, seed=ec.seed) for name, path in adapters.items()}

        result = stage.run_eval(cfg, sources.hf_loader, backend, generators)
    except ImportError as e:
        print(f"error: libraries missing (vllm needs a GPU machine): pip install -r finetune/requirements-train.txt ({e})",
              file=sys.stderr)
        return 1
    except (ConfigError, EmptyStageError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"final model: {final}")
    print(f"gate: {'PASSED' if result.passed else 'FAILED'} "
          f"(average {result.final_avg:.1f}, base {result.base_avg:.1f})")
    for reason in result.reasons:
        print(f"  - {reason}")
    print(f"report: {cfg.work_dir / 'eval' / 'report.md'}")
    return 0 if result.passed else 3


def _export(config: str) -> int:
    import subprocess

    from finetune.config import ConfigError, load_config
    from finetune.export.build import ExportError
    from finetune.export.gate import GateError

    try:
        cfg = load_config(config)
        from finetune.export.stage import run_export
        report = run_export(cfg)
    except GateError as e:
        print(f"error: {e}", file=sys.stderr)
        print(f"see {cfg.work_dir / 'eval' / 'report.md'}", file=sys.stderr)
        return 3
    except ImportError as e:
        print(f"error: training libraries missing: pip install -r finetune/requirements-train.txt ({e})",
              file=sys.stderr)
        return 1
    except (ConfigError, ExportError, subprocess.CalledProcessError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"model: {report.model_name} (from {report.final_model})")
    print(f"gguf: {report.gguf} ({report.size_bytes / 1e9:.2f} GB)\nsha256: {report.sha256}")
    if not report.created:
        print(f"ollama not run here: cd {report.gguf.parent} && ollama create {report.model_name} -f Modelfile")
    print(f"report: {report.gguf.parent / 'report.md'}")
    return 0


def _bench_languages(spec) -> list[str]:
    """benchmark-এর ভাষা, Docker image আগে থেকে দেখার জন্য: subset-এর শেষ অংশ, না থাকলে python।"""
    from finetune.eval.bench import _language
    if not spec.subsets:
        return ["python"]
    return [_language(s.rsplit("-", 1)[-1]) for s in spec.subsets]


if __name__ == "__main__":
    sys.exit(main())
