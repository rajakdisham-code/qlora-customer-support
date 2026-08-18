import os
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    TrainerCallback,
    DataCollatorForLanguageModeling,
)
from peft import (
    LoraConfig,
    prepare_model_for_kbit_training,
    get_peft_model,
)

# ============================================================
# QLoRA Customer Support Fine-Tuning
# ============================================================

MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
DATA_PATH = "/kaggle/input/datasets/rajakhitesh/qlora-customer-support-training-data"

OUTPUT_DIR = "/kaggle/working/qwen-customer-support"
FINAL_DIR = "/kaggle/working/qwen-customer-support-final"

# Full training split: 21,497 examples
MAX_LENGTH = 128

# ------------------------------------------------------------
# 1. Dataset
# ------------------------------------------------------------
dataset = load_dataset(
    "json",
    data_files={
        "train": f"{DATA_PATH}/train.jsonl",
        "validation": f"{DATA_PATH}/validation.jsonl",
        "test": f"{DATA_PATH}/test.jsonl",
    },
)

print("Dataset:", dataset)

# ------------------------------------------------------------
# 2. Tokenizer
# ------------------------------------------------------------
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# ------------------------------------------------------------
# 3. 4-bit NF4 base model
# ------------------------------------------------------------
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
)

# ------------------------------------------------------------
# 4. LoRA / PEFT
# ------------------------------------------------------------
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
)

model.config.use_cache = False
model = prepare_model_for_kbit_training(model)
model = get_peft_model(model, peft_config)

model.print_trainable_parameters()

# ------------------------------------------------------------
# 5. Instruction / chat-template formatting
# ------------------------------------------------------------
def format_example(example):
    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful customer support assistant. "
                "Provide clear, polite, and accurate assistance."
            ),
        },
        {"role": "user", "content": example["instruction"]},
        {"role": "assistant", "content": example["response"]},
    ]

    return {
        "text": tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
    }


formatted_dataset = dataset.map(
    format_example,
    remove_columns=dataset["train"].column_names,
)

# Full 21,497-example training split
train_data = formatted_dataset["train"]

# ------------------------------------------------------------
# 6. Tokenization
# ------------------------------------------------------------
def tokenize_function(example):
    return tokenizer(
        example["text"],
        truncation=True,
        max_length=MAX_LENGTH,
    )


tokenized_train = train_data.map(
    tokenize_function,
    batched=True,
    remove_columns=["text"],
)

# ------------------------------------------------------------
# 7. Data collator
# ------------------------------------------------------------
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False,
)

# ------------------------------------------------------------
# 8. Automatic final adapter persistence
# ------------------------------------------------------------
class FinalSaveCallback(TrainerCallback):
    def on_train_end(self, args, state, control, model=None, **kwargs):
        if model is not None:
            os.makedirs(FINAL_DIR, exist_ok=True)
            model.save_pretrained(FINAL_DIR)
            tokenizer.save_pretrained(FINAL_DIR)
            print("FINAL ADAPTER SAVED:", FINAL_DIR)


# ------------------------------------------------------------
# 9. Training configuration
# ------------------------------------------------------------
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,

    num_train_epochs=1,

    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,

    learning_rate=2e-4,
    logging_steps=50,

    # Validation can be enabled for a longer production run.
    eval_strategy="no",

    # Recovery checkpointing
    save_strategy="steps",
    save_steps=500,
    save_total_limit=3,

    # Memory / compute optimization
    bf16=True,
    gradient_checkpointing=True,
    optim="paged_adamw_8bit",

    warmup_steps=100,
    lr_scheduler_type="cosine",

    report_to="none",
    remove_unused_columns=False,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    data_collator=data_collator,
    callbacks=[FinalSaveCallback()],
)

print("Starting QLoRA training...")
print("Training examples:", len(tokenized_train))
print("Trainable parameters: ~0.96%")
print("Quantization: 4-bit NF4")
print("Optimizer: 8-bit paged AdamW")
print("Precision: BF16")

train_result = trainer.train()

print("QLoRA TRAINING COMPLETED")
print(train_result)

# ------------------------------------------------------------
# 10. Final artifact verification
# ------------------------------------------------------------
adapter_file = os.path.join(FINAL_DIR, "adapter_model.safetensors")

if not os.path.exists(adapter_file):
    raise FileNotFoundError(
        "adapter_model.safetensors was not found in the final adapter directory."
    )

print("FINAL ADAPTER VERIFIED:", adapter_file)
