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

    print(f"stage '{args.stage}' is not implemented yet", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
