"""Clean the Bitext customer-support data and write stratified 80/10/10 splits."""
import argparse
import json
from pathlib import Path

from datasets import load_dataset
from sklearn.model_selection import train_test_split

HF_DATASET = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
COLUMNS = ["instruction", "response", "category", "intent"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", help="local Bitext CSV (default: download from Hugging Face)")
    parser.add_argument("--out", default="data/processed")
    args = parser.parse_args()

    if args.csv:
        dataset = load_dataset("csv", data_files=args.csv, split="train")
    else:
        dataset = load_dataset(HF_DATASET, split="train")

    df = dataset.to_pandas()[COLUMNS].dropna()
    for column in COLUMNS:
        df[column] = df[column].astype(str).str.strip()
    df = df[(df.instruction != "") & (df.response != "")]
    df = df.drop_duplicates(subset=["instruction", "response"])

    train, rest = train_test_split(df, test_size=0.2, random_state=42, stratify=df.intent)
    val, test = train_test_split(rest, test_size=0.5, random_state=42, stratify=rest.intent)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, split in [("train", train), ("validation", val), ("test", test)]:
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for row in split.to_dict("records"):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{name}: {len(split)}")


if __name__ == "__main__":
    main()
