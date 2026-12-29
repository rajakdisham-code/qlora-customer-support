# Customer Support LLM: QLoRA on Qwen2.5-3B-Instruct

Fine-tunes Qwen2.5-3B-Instruct on the Bitext customer-support dataset with 4-bit NF4 quantization and LoRA, sized for a single NVIDIA T4.

## Design choices

| Choice | Reason |
|---|---|
| Loss on the reply only | The system prompt and question are masked, so training targets the answer |
| 768-token limit, long examples dropped | Replies are never cut off mid-sentence |
| FP16 compute | The T4 has no native BF16 support |
| LoRA r=16, alpha=32 on attention and MLP projections | About 1% of parameters are trainable |
| Validation every 200 steps, best checkpoint kept | Guards against saving a worse final model |
| Automatic resume | Survives an interrupted Kaggle session |

## Run

```bash
pip install -r requirements.txt
python prepare_data.py
python train.py --limit 200     # quick smoke test
python train.py --output_dir outputs/full
python evaluate.py --adapter outputs/full/adapter
python app.py --adapter outputs/full/adapter --share
```

## Data

26,872 examples over 27 intents, split 80/10/10 by intent (seed 42): 21,497 train, 2,687 validation, 2,688 test.

## Evaluation

`evaluate.py` compares the base and fine-tuned model on 200 test examples using reply perplexity (lower is better) and ROUGE-L (higher is better), and saves side-by-side answers to `results/samples.jsonl`.

Results on 200 held-out test examples:

| Model | Perplexity | ROUGE-L |
|---|---:|---:|
| Base | 6.24 | 0.207 |
| Fine-tuned | 1.77 | 0.437 |

One training epoch on a single T4 took about 2 h 56 min. The evaluated adapter is the best validated checkpoint (step 1200 of 1344, validation loss 0.584).

### Sanity checks (`python analyze.py`)

| Method | ROUGE-L | 95% CI |
|---|---:|---:|
| Base model | 0.207 | 0.198 to 0.216 |
| Retrieval (reply of the most similar training question) | 0.375 | 0.358 to 0.392 |
| Fine-tuned model | 0.437 | 0.419 to 0.455 |

The fine-tuned model scores higher than the base model on 196 of 200 examples. Simple retrieval also does well, which shows how template-like the dataset is: 14.5% of test questions appear in training after normalizing case and punctuation, and most others have a close paraphrase there.

### Example

**Customer:** I habe got to file a complaint

**Base model:** Of course, I'd be happy to help you with that. Could you please provide me with some details about the issue so I can assist you better? What is the nature of the complaint and where should it be filed?

**Fine-tuned:** I'm sorry to hear that you need to file a complaint. Your feedback is important to us, and we take complaints seriously. To ensure that your complaint is properly addressed, I recommend reaching out to our dedicated customer support team. They will guide you through the process and provide you with the necessary assistance. You can contact them by phone at {{Customer Support Phone Number}} or through the Live Chat on our website at {{Website URL}}. Rest assured, we are committed to resolving any issues you may have and improving our services based on your feedback.

## Limitations

- The fine-tuned model can state website steps it cannot verify, or offer to carry out actions such as unsubscribing that it has no ability to perform.
- The data is synthetic and template-like, and similar phrasings can appear in both train and test, so scores will overstate performance on real customers.
- Perplexity and ROUGE-L measure similarity to the dataset's style, not factual correctness.
- Replies contain placeholders such as `{{Order Number}}` that a real system would have to fill.
- The model has no access to orders or accounts and handles one turn at a time.
