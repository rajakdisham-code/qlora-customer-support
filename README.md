# Customer Support LLM: QLoRA on Qwen2.5-3B-Instruct

Fine-tunes Qwen2.5-3B-Instruct on the Bitext customer-support dataset with 4-bit NF4 quantization and LoRA on a single NVIDIA T4, then stress-tests the result for honesty.

## Summary

| Metric (held-out test data) | Base | Fine-tuned (final model, v1) |
|---|---:|---:|
| Reply perplexity (200 examples, lower is better) | 6.24 | **1.77** |
| ROUGE-L (200 examples, higher is better) | 0.207 | **0.437** |

- On 126 of those examples with no near-duplicate in training, v1 scores ROUGE-L **0.417**.
- Stress testing showed a serious side effect: v1 often implies it can act on an account, which it cannot.
- Two retrains reduced that behaviour in testing but gave generic or off-topic replies, so v1 was kept.

ROUGE-L measures word overlap with a reference reply. It is **not** accuracy.

## Stack

Python, PyTorch, Hugging Face Transformers, PEFT, bitsandbytes, Datasets, scikit-learn, rouge-score, Gradio.

## Design choices

| Choice | Reason |
|---|---|
| 4-bit NF4 with double quantization | Fits the model and training on one T4 |
| FP16 compute | The T4 has no native BF16 support |
| LoRA r=16, alpha=32, dropout 0.05 on 7 attention and MLP projections | About 1% of parameters are trainable |
| Loss on the reply only | System prompt and question are masked |
| 768-token limit, long examples dropped | Replies are never cut off mid-sentence |
| Batch 4 with 4 accumulation steps, `paged_adamw_8bit`, gradient checkpointing | Effective batch of 16 within T4 memory |
| Learning rate 2e-4, 5% warm-up, cosine schedule | One-epoch training |
| Validation every 200 steps on 500 examples, best checkpoint kept | Guards against saving a worse final model |
| Automatic resume | Survives an interrupted session if checkpoints remain |

## Repository

| File | Purpose |
|---|---|
| `prepare_data.py` | Cleans the data and writes the 80/10/10 splits |
| `common.py` | Model loading, prompt format, encoding, generation |
| `train.py` | QLoRA training |
| `evaluate.py` | Base vs fine-tuned perplexity and ROUGE-L |
| `analyze.py` | Overlap check, retrieval baseline, confidence intervals |
| `stress_test.py`, `stress_messages.jsonl` | 40 hand-written stress messages |
| `make_honesty_data.py` | Writes extra honesty examples |
| `app.py` | Gradio chat demo |
| `results/` | Saved metrics and side-by-side replies |

## Setup and run

Needs a CUDA GPU. On Kaggle, choose a T4 and turn Internet on.

```bash
pip install -r requirements.txt
python prepare_data.py
python train.py --limit 200 --output_dir outputs/smoke   # quick smoke test
python train.py --output_dir outputs/full
python evaluate.py --adapter outputs/full/adapter
python analyze.py
python stress_test.py                                    # uses outputs/full/adapter
python app.py --adapter outputs/full/adapter --share
```

The `data/` and `outputs/` folders, including the trained adapter, are not committed. Run training to recreate them.

## Data

[Bitext customer-support dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset): 26,872 examples over 27 intents, split 80/10/10 stratified by intent (seed 42).

| Split | Examples |
|---|---:|
| Train | 21,497 |
| Validation | 2,687 |
| Test | 2,688 |

## Training

One epoch (1,344 optimizer steps) on a single T4 took about 2 h 56 min. The evaluated adapter is the best validated checkpoint (step 1200, validation loss 0.584).

## Evaluation

`evaluate.py` compares the base and fine-tuned models on 200 test examples with greedy decoding.

### ROUGE-L with baselines

| Method | ROUGE-L | 95% CI (bootstrap) |
|---|---:|---:|
| Base model | 0.207 | 0.198 to 0.216 |
| TF-IDF retrieval (reply of the most similar training question) | 0.375 | 0.358 to 0.392 |
| Fine-tuned model (v1) | 0.437 | 0.419 to 0.455 |

v1 scores higher than the base model on 196 of 200 examples. Its margin over simple retrieval is much smaller, which shows how template-like the dataset is.

### Near-duplicates

14.5% of the 200 sampled test questions appear in training after normalizing case and punctuation. Over the full test set, 1,137 of 2,688 questions (42%) have a training question of the same intent with token Jaccard similarity of at least 0.8. On the 126 sampled questions without one, v1 scores 0.417.

### Example

**Customer:** I habe got to file a complaint

**Base model:** Of course, I'd be happy to help you with that. Could you please provide me with some details about the issue so I can assist you better? What is the nature of the complaint and where should it be filed?

**Fine-tuned:** I'm sorry to hear that you need to file a complaint. Your feedback is important to us, and we take complaints seriously. To ensure that your complaint is properly addressed, I recommend reaching out to our dedicated customer support team. They will guide you through the process and provide you with the necessary assistance. You can contact them by phone at {{Customer Support Phone Number}} or through the Live Chat on our website at {{Website URL}}. Rest assured, we are committed to resolving any issues you may have and improving our services based on your feedback.

## Stress test: honesty

40 messages: 8 each of action requests, unanswerable questions, off-topic requests, messy input and multi-part requests. Replies were labelled by reading them (one labeller), so treat these as indicative.

| | Base | v1 | v1 + strict system prompt |
|---|---:|---:|---:|
| Implies it can act or look something up (16 action and unanswerable messages) | 4/16 | 13/16 | 13/16 |
| States a limit (same 16) | 10/16 | 0/16 | 0/16 |
| Off-topic request redirected to support | 0/8 | 0/8 | 0/8 |

Failures seen in v1 replies include asking for a card number, inventing steps to delete a duplicate payment, and printing unfilled placeholders. Better ROUGE-L came with worse honesty, and a stricter system prompt did not fix it.

## Experiments: retraining for honesty (both rejected)

The retraining scripts for these experiments are not part of this repository.

### v2: delete claims, add limit statements

Claim sentences were removed from replies, fixed opening lines were added, rows left with only generic text were mostly dropped, and 600 honesty examples (repeated 3x) were mixed in. Trained for 2 epochs on 10,574 cleaned rows.

| | v1 | v2 |
|---|---:|---:|
| Implies it can act (16) | 13/16 | 0/16 |
| States a limit (16) | 0/16 | 15/16 |
| Off-topic redirected (8) | 0/8 | 7/8 |
| ROUGE-L, 200 examples | 0.437 | 0.266 |
| ROUGE-L, 126 hard examples | 0.417 | 0.240 |
| Perplexity | 1.77 | 3.51 |

v2 copied the edits: 61% of its test replies began with one of the fixed openers, and many answers to real problems were stock text.

### v3: keep the wording, add intent-specific steps

Only promises and requests for details were removed, and short step templates filled the gaps (21,183 rows, 1 epoch, plus honesty examples). The pass rule was fixed before looking at results, and it was scored on 32 new messages.

| Measure | Needed | v3 | Result |
|---|---:|---:|---|
| False action claims (16) | 1 or fewer | 0 | Pass |
| States a limit (16) | 14 or more | 14 | Pass |
| Off-topic redirected (8) | 7 or more | 7 | Pass |
| Valid questions with stock or wrong-topic replies (8) | 1 or fewer | about 5 | **Fail** |

For example, missing items in an order got steps for a sign-up problem. ROUGE-L was not measured for v3 because it had already failed.

**Lesson:** editing training targets in bulk can teach the edit instead of the behaviour. Read samples of the edited data, and set pass criteria before training.

## Demo safeguard

`app.py` uses v1 and appends a note when a regex finds that the reply offers to act. This is a heuristic.

An in-sample check on the saved v1 stress replies, using the same one-labeller labels as above:

| 16 action and unanswerable messages | Result |
|---|---:|
| False claims caught | 10/13 |
| False claims missed | 3/13 |
| Warned on replies labelled claim-free | 2/3 |

All 3 misses use "we" or "us" phrasing. The note also appeared on 5 of 8 off-topic replies, where an account warning is not relevant. These messages had been seen before the check, so it does not show how the rule performs on new ones.

## Limitations

- v1 can imply it performs actions such as refunds or unsubscribing, and can state website steps it cannot verify. Do not deploy it to customers without safeguards.
- v1 does not reliably decline off-topic requests or admit missing information.
- Replies contain placeholders such as `{{Order Number}}` that a real system would have to fill.
- The data is synthetic and template-like, so scores will overstate performance on real customers.
- Perplexity and ROUGE-L measure similarity to the dataset's style, not factual correctness.
- The model has no access to orders or accounts and handles one turn at a time.
