"""sample ধাপের প্রশ্ন: সমস্যার বর্ণনা, তারপর কোন ভাষায়, কোন signature-এ, কীভাবে উত্তর দিতে হবে।

"main লিখো না, input পোড়ো না" বলা হয় যাতে উত্তর test-এর সাথে সহজে চলে; না মানলেও harness.py সামলায়।
"""

from __future__ import annotations

from finetune.problems.schema import Problem
from finetune.sandbox.harness import DISPLAY_NAMES, fence_tag

# test যেখান থেকে ডাকে, সমাধান সেখানে থাকতে হবে
PLACEMENT = {
    "java": "Put it in `class Solution` as a static method.",
    "c#": "Put it in `class Solution` (no namespace) as a static method.",
    "go": "Use `package main`.",
    "shell": "Write it as a Bash function.",
}

SAMPLE_RULES = "Write the solution in {name}.{signature}{placement}\nPut the whole solution in one ```{tag} code block. " \
               "Do not write a main function, example usage, or code that reads input."


def user_message(problem: Problem) -> str:
    tag = fence_tag(problem.language)
    if problem.signature:
        signature = f"\nUse exactly this signature:\n```{tag}\n{problem.signature}\n```"
    elif problem.entry_point:
        signature = f" Use the function name `{problem.entry_point}`."
    else:
        signature = ""
    placement = PLACEMENT.get(problem.language, "")
    rules = SAMPLE_RULES.format(name=DISPLAY_NAMES.get(problem.language, problem.language), signature=signature,
                                placement=("\n" + placement) if placement else "", tag=tag)
    return problem.prompt.strip() + "\n\n" + rules


def build_messages(problem: Problem, system_prompt: str) -> list[dict]:
    return [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_message(problem)}]
