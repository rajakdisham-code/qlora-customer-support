"""QLoRA fine-tuning of Qwen2.5-3B-Instruct on customer-support data."""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")  # one GPU, also on Kaggle T4 x2

import argparse

import torch
from datasets import concatenate_datasets, load_dataset
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import Trainer, TrainingArguments, set_seed
from transformers.trainer_utils import get_last_checkpoint

from common import encode, load_base_model, load_tokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/processed")
    parser.add_argument("--output_dir", default="outputs")
    parser.add_argument("--max_length", type=int, default=768)
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--limit", type=int, help="train on N examples (smoke test)")
    parser.add_argument("--adapter", help="continue training from this adapter")
    parser.add_argument("--extra", help="extra JSONL examples to mix into training")
    parser.add_argument("--sample", type=int, help="random N original examples to use")
    parser.add_argument("--lr", type=float, default=2e-4)
    args = parser.parse_args()
    set_seed(42)

    tokenizer = load_tokenizer()
    data = load_dataset(
        "json",
        data_files={
            "train": f"{args.data_dir}/train.jsonl",
            "validation": f"{args.data_dir}/validation.jsonl",
        },
    )

    def tokenize(split):
        columns = split.column_names
        split = split.map(
            lambda ex: encode(tokenizer, ex["instruction"], ex["response"]),
            remove_columns=columns,
        )
        total = len(split)
        # Drop over-long examples instead of cutting their endings off.
        split = split.filter(lambda ex: len(ex["input_ids"]) <= args.max_length)
        print(f"kept {len(split)}/{total} examples within {args.max_length} tokens")
        return split

    train_data = data["train"]
    if args.sample:
        train_data = train_data.shuffle(seed=42).select(range(min(args.sample, len(train_data))))
    if args.extra:
        extra = load_dataset("json", data_files=args.extra, split="train")
        columns = ["instruction", "response"]
        train_data = concatenate_datasets(
            [train_data.select_columns(columns)] + [extra.select_columns(columns)] * 3
        ).shuffle(seed=42)
    train = tokenize(train_data)
    if args.limit:
        train = train.select(range(min(args.limit, len(train))))
    val = tokenize(data["validation"].shuffle(seed=42).select(range(500)))

    def collate(batch):
        width = max(len(ex["input_ids"]) for ex in batch)

        def pad(key, value):
            return torch.tensor([ex[key] + [value] * (width - len(ex[key])) for ex in batch])

        input_ids = pad("input_ids", tokenizer.pad_token_id)
        return {
            "input_ids": input_ids,
            "attention_mask": (input_ids != tokenizer.pad_token_id).long(),
            "labels": pad("labels", -100),
        }

    model = load_base_model()
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model, gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=True)
    else:
        model = get_peft_model(
            model,
            LoraConfig(
                r=16,
                lora_alpha=32,
                lora_dropout=0.05,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=[
                    "q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj",
                ],
            ),
        )
    model.print_trainable_parameters()

    checkpoints = os.path.join(args.output_dir, "checkpoints")
    training_args = TrainingArguments(
        output_dir=checkpoints,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=args.lr,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        optim="paged_adamw_8bit",
        fp16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=25,
        eval_strategy="steps",
        eval_steps=200,
        save_strategy="steps",
        save_steps=200,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        remove_unused_columns=False,
        label_names=["labels"],
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train,
        eval_dataset=val,
        data_collator=collate,
    )

    last = get_last_checkpoint(checkpoints) if os.path.isdir(checkpoints) else None
    trainer.train(resume_from_checkpoint=last)

    adapter_dir = os.path.join(args.output_dir, "adapter")
    trainer.model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    trainer.save_state()
    print("Adapter saved to", adapter_dir)


if __name__ == "__main__":
    main()
