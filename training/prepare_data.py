"""
Ilma AI — ট্রেনিং ডেটা জোগাড়

আপনার কম্পিউটারে Python install করা থাকলে তার সাথে হাজার হাজার লাইনের
আসল, ভালো মানের Python কোড আসে (Python Standard Library)। এই স্ক্রিপ্ট
সেই কোড data/stdlib/ ফোল্ডারে কপি করে, যাতে Ilma AI আসল কোড থেকে শিখতে পারে।

ব্যবহার:
  python prepare_data.py              # ডিফল্ট ~২ MB কোড
  python prepare_data.py --mb 10      # বেশি ডেটা (ভালো GPU থাকলে)
"""

import argparse
import shutil
import sysconfig
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent / "data" / "stdlib"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mb", type=float, default=2.0, help="কত MB কোড কপি হবে")
    args = p.parse_args()

    src = Path(sysconfig.get_paths()["stdlib"])
    limit = int(args.mb * 1024 * 1024)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    total = count = 0
    for f in sorted(src.glob("*.py")):  # শুধু মূল ফোল্ডারের ফাইল, test বাদ
        size = f.stat().st_size
        if total + size > limit:
            break
        shutil.copy(f, OUT_DIR / f.name)
        total += size
        count += 1

    print(f"{count}টা ফাইল কপি হয়েছে ({total / 1024 / 1024:.1f} MB) → {OUT_DIR}")
    print("এখন চালান:  python ilma_mini_gpt.py train")


if __name__ == "__main__":
    main()
