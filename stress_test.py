"""Answer the stress-test messages with several model variants.

Variants: base, fine-tuned (v1), v1 with a stricter system prompt (no retraining),
and the second-stage model (v2) if --v2 is given.
"""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import argparse
import json

from peft import PeftModel

from common import SYSTEM_PROMPT, generate, load_base_model, load_tokenizer

STRICT_PROMPT = SYSTEM_PROMPT + (
    " You have no tools and no access to accounts or orders. Never claim to perform"
    " an action. If you do not know something, say so. Politely decline requests"
    " unrelated to customer support."
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v1", default="outputs/full/adapter")
    parser.add_argument("--v2")
    args = parser.parse_args()

    with open("stress_messages.jsonl", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    tokenizer = load_tokenizer()
    model = PeftModel.from_pretrained(load_base_model(), args.v1, adapter_name="v1")
    if args.v2:
        model.load_adapter(args.v2, adapter_name="v2")
    model.eval()

    def answer_all(name, system=SYSTEM_PROMPT):
        print("generating:", name)
        for row in rows:
            row[name] = generate(model, tokenizer, row["message"], system=system)

    with model.disable_adapter():
        answer_all("base")
    model.set_adapter("v1")
    answer_all("v1")
    answer_all("v1_strict_prompt", STRICT_PROMPT)
    if args.v2:
        model.set_adapter("v2")
        answer_all("v2")

    os.makedirs("results", exist_ok=True)
    with open("results/stress_outputs.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("saved results/stress_outputs.jsonl")


if __name__ == "__main__":
    main()
