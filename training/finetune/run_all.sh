#!/usr/bin/env bash
# Ilma fine-tune-এর সব ধাপ এক command-এ (GPU আর Docker আছে এমন VM-এ)। training/ ফোল্ডার থেকে চালান:
#
#   bash finetune/run_all.sh [config]          (ডিফল্ট: finetune/configs/spark.yaml)
#
# environment:
#   HF_TOKEN      Hugging Face token (শুধু environment-এ; কোনো ফাইলে লেখা হয় না, এখানে ছাপাও হয় না)
#   FROM / TO     কোন ধাপ থেকে কোন ধাপ পর্যন্ত, যেমন FROM=dpo (মাঝপথে থামলে আবার শুরু)
#   ONLY          শুধু এই ধাপগুলো, যেমন ONLY="data sft eval export" (CPU-তে; ক্রম সবসময় pipeline-এর)
#   SKIP_IMAGES=1 Docker image নামানো/বানানো বাদ
#   PYTHON        কোন python (ডিফল্ট: python)
#
# eval-এর release gate fail করলে export-এর আগেই exit 3। প্রতিটা ধাপের log: <work_dir>/logs/<ধাপ>.log
set -euo pipefail

CONFIG="${1:-finetune/configs/spark.yaml}"
PYTHON="${PYTHON:-python}"
STAGES=(data bangla sft problems sample execute dpo eval export)
FROM="${FROM:-data}"
TO="${TO:-export}"

index_of() {
  local i
  for i in "${!STAGES[@]}"; do
    if [[ "${STAGES[$i]}" == "$1" ]]; then echo "$i"; return 0; fi
  done
  return 1
}

start=$(index_of "$FROM") || { echo "unknown stage in FROM: $FROM (one of: ${STAGES[*]})" >&2; exit 2; }
end=$(index_of "$TO") || { echo "unknown stage in TO: $TO (one of: ${STAGES[*]})" >&2; exit 2; }
if (( start > end )); then echo "FROM ($FROM) comes after TO ($TO)" >&2; exit 2; fi
for s in ${ONLY:-}; do
  index_of "$s" >/dev/null || { echo "unknown stage in ONLY: $s (one of: ${STAGES[*]})" >&2; exit 2; }
done
if [[ ! -f "$CONFIG" ]]; then echo "config not found: $CONFIG" >&2; exit 2; fi
if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "warning: HF_TOKEN is not set; gated or private Hugging Face datasets will fail to load" >&2
fi

WORK_DIR=$("$PYTHON" -c 'import sys; from finetune.config import load_config; print(load_config(sys.argv[1]).work_dir)' "$CONFIG")
LOGS="$WORK_DIR/logs"
mkdir -p "$LOGS"

# সব ভাষার image নামানো, তারপর দুটো একই নামে আবার বানানো: evalplus-এর test numpy চায়,
# MultiPL-E-এর Perl test Test::Deep চায় (stock image-এ নেই)।
prepare_images() {
  local refs py perl
  refs=$("$PYTHON" -c 'import sys
from finetune.config import load_config
from finetune.sandbox.runners import RUNNERS, image_ref
reg = load_config(sys.argv[1]).sandbox.registry
print("\n".join(sorted({image_ref(r, reg) for r in RUNNERS.values()})))
print("PY", image_ref(RUNNERS["python"], reg))
print("PL", image_ref(RUNNERS["perl"], reg))' "$CONFIG")
  py=$(grep '^PY ' <<<"$refs" | cut -d' ' -f2)
  perl=$(grep '^PL ' <<<"$refs" | cut -d' ' -f2)
  grep -v '^P[YL] ' <<<"$refs" | while read -r img; do
    echo "pulling $img"
    docker pull -q "$img"
  done
  printf 'FROM %s\nRUN pip install --no-cache-dir numpy\n' "$py" | docker build -q -t "$py" -
  printf 'FROM %s\nRUN cpanm -n Test::Deep\n' "$perl" | docker build -q -t "$perl" -
}

images_ready=0
for (( i = start; i <= end; i++ )); do
  stage="${STAGES[$i]}"
  if [[ -n "${ONLY:-}" && " $ONLY " != *" $stage "* ]]; then continue; fi
  if [[ "$images_ready" == 0 && "${SKIP_IMAGES:-0}" != 1 && "$stage" =~ ^(problems|execute|eval)$ ]]; then
    prepare_images
    images_ready=1
  fi
  args=(-m finetune "$stage" --config "$CONFIG")
  if [[ "$stage" == sft || "$stage" == dpo ]]; then args+=(--resume); fi
  echo "==> $stage (log: $LOGS/$stage.log)"
  set +e
  "$PYTHON" "${args[@]}" 2>&1 | tee "$LOGS/$stage.log"
  code=${PIPESTATUS[0]}
  set -e
  if (( code == 3 )) && [[ "$stage" == eval || "$stage" == export ]]; then
    echo "release gate failed: see $WORK_DIR/eval/report.md (export was not run)" >&2
    exit 3
  fi
  if (( code != 0 )); then
    echo "stage $stage failed (exit $code): see $LOGS/$stage.log; fix it, then run again with FROM=$stage" >&2
    exit "$code"
  fi
done
echo "done: $FROM → $TO. reports are under $WORK_DIR"
