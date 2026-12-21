"""এক command-এ সব ধাপ:  python -m finetune <ধাপ> --config finetune/configs/spark.yaml"""

from __future__ import annotations

import argparse
import logging
import sys

STAGES = ("data", "bangla", "sft", "sample", "execute", "dpo", "eval", "export")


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
    parser.add_argument("--resume", action="store_true", help="sft: শেষ checkpoint থেকে আবার শুরু")
    args = parser.parse_args(argv)
    _show_logs()

    if args.stage == "bangla":
        return _bangla(args.config)
    if args.stage == "sft":
        return _sft(args.config, args.resume)
    if args.stage == "execute":
        return _execute(args.config)
    if args.stage != "data":
        print(f"stage '{args.stage}' is not implemented yet", file=sys.stderr)
        return 2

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


def _execute(config: str) -> int:
    from finetune.config import ConfigError, load_config
    from finetune.data.pipeline import EmptyStageError
    from finetune.execute import stage
    from finetune.execute.stage import STATUSES
    from finetune.sandbox import backend

    try:
        cfg = load_config(config)
        if cfg.sandbox.backend == "docker":
            problem = backend.docker_available()
            if problem:
                print(f"error: docker is not available: {problem}", file=sys.stderr)
                return 1
            missing = backend.missing_images(stage.images_needed(cfg))
            if missing:
                print("error: these Docker images are not pulled yet: " + ", ".join(missing), file=sys.stderr)
                print("pull them first, e.g.: " + " && ".join(f"docker pull {m}" for m in missing), file=sys.stderr)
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


if __name__ == "__main__":
    sys.exit(main())
