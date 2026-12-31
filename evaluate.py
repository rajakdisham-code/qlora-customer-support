"""Compare the base and fine-tuned model on the held-out test split."""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import argparse
import json
import math

import torch
from datasets import load_dataset
from peft import PeftModel
from rouge_score import rouge_scorer

from common import encode, generate, load_base_model, load_tokenizer


@torch.no_grad()
def perplexity(model, tokenizer, rows):
    """Perplexity over the reference reply tokens only."""
    loss_sum, count = 0.0, 0
    for row in rows:
        ex = encode(tokenizer, row["instruction"], row["response"])
        input_ids = torch.tensor([ex["input_ids"]], device=model.device)
        labels = torch.tensor([ex["labels"]], device=model.device)
        loss = model(input_ids=input_ids, labels=labels).loss.item()
        tokens = int((labels[:, 1:] != -100).sum())
        loss_sum += loss * tokens
        count += tokens
    return math.exp(loss_sum / count)


def score(model, tokenizer, rows):
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    outputs = [generate(model, tokenizer, row["instruction"]) for row in rows]
    rouge = sum(
        scorer.score(row["response"], out)["rougeL"].fmeasure
        for row, out in zip(rows, outputs)
    ) / len(rows)
    return {"perplexity": perplexity(model, tokenizer, rows), "rougeL": rouge}, outputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/processed")
    parser.add_argument("--adapter", default="outputs/adapter")
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    test = load_dataset("json", data_files=f"{args.data_dir}/test.jsonl", split="train")
    rows = list(test.shuffle(seed=42).select(range(min(args.samples, len(test)))))

    tokenizer = load_tokenizer()
    model = PeftModel.from_pretrained(load_base_model(), args.adapter)
    model.eval()

    with model.disable_adapter():
        base, base_outputs = score(model, tokenizer, rows)
    tuned, tuned_outputs = score(model, tokenizer, rows)

    os.makedirs(args.out, exist_ok=True)
    with open(f"{args.out}/metrics.json", "w", encoding="utf-8") as f:
        json.dump({"samples": len(rows), "base": base, "fine_tuned": tuned}, f, indent=2)
    with open(f"{args.out}/samples.jsonl", "w", encoding="utf-8") as f:
        for row, b, t in zip(rows, base_outputs, tuned_outputs):
            record = {
                "instruction": row["instruction"],
                "reference": row["response"],
                "base": b,
                "fine_tuned": t,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"| Model | Perplexity | ROUGE-L |\n|---|---:|---:|")
    print(f"| Base | {base['perplexity']:.2f} | {base['rougeL']:.3f} |")
    print(f"| Fine-tuned | {tuned['perplexity']:.2f} | {tuned['rougeL']:.3f} |")


if __name__ == "__main__":
    main()
