"""Sanity checks on the saved predictions: overlap, retrieval baseline, confidence intervals.

Run after prepare_data.py and evaluate.py. No GPU needed.
"""
import json
import re

import numpy as np
from rouge_score import rouge_scorer
from sklearn.feature_extraction.text import TfidfVectorizer


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def norm(text):
    return re.sub(r"\W+", " ", text.lower()).strip()


def main():
    train = load("data/processed/train.jsonl")
    samples = load("results/samples.jsonl")
    n = len(samples)

    questions = [norm(r["instruction"]) for r in train]
    seen = set(questions)
    print(f"test questions also in train: {sum(norm(s['instruction']) in seen for s in samples) / n:.1%}")

    # Baseline without an LLM: reuse the reply of the most similar training question.
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2)
    index = vectorizer.fit_transform(questions)
    similarity = vectorizer.transform([norm(s["instruction"]) for s in samples]) @ index.T
    nearest = similarity.toarray().argmax(axis=1)

    outputs = {
        "base": [s["base"] for s in samples],
        "retrieval": [train[i]["response"] for i in nearest],
        "fine_tuned": [s["fine_tuned"] for s in samples],
    }
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    draws = np.random.default_rng(0).integers(0, n, (10000, n))
    for name, replies in outputs.items():
        scores = np.array([
            scorer.score(s["reference"], reply)["rougeL"].fmeasure
            for s, reply in zip(samples, replies)
        ])
        low, high = np.percentile(scores[draws].mean(axis=1), [2.5, 97.5])
        print(f"{name:11s} ROUGE-L {scores.mean():.3f}  95% CI [{low:.3f}, {high:.3f}]")


if __name__ == "__main__":
    main()
