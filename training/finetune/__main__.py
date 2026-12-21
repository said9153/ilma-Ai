"""এক command-এ সব ধাপ:  python -m finetune <ধাপ> --config finetune/configs/spark.yaml"""

from __future__ import annotations

import argparse
import sys

STAGES = ("data", "sft", "sample", "execute", "dpo", "eval", "export")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m finetune", description="Ilma AI fine-tune pipeline")
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--config", required=True, help="YAML config ফাইল")
    args = parser.parse_args(argv)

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


if __name__ == "__main__":
    sys.exit(main())
