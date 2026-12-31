"""Settings and helpers shared by training, evaluation and the demo."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
SYSTEM_PROMPT = (
    "You are a helpful customer support assistant. "
    "Provide clear, polite, and accurate assistance."
)


def load_tokenizer():
    return AutoTokenizer.from_pretrained(MODEL_NAME)


def load_base_model():
    # The NVIDIA T4 has no native BF16 support, so compute in FP16.
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    return AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb,
        torch_dtype=torch.float16,
        device_map={"": 0},
    )


def prompt_text(tokenizer, instruction, system=SYSTEM_PROMPT):
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": instruction},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def encode(tokenizer, instruction, response):
    """Return input_ids and labels. Only the reply contributes to the loss."""
    prompt = tokenizer(
        prompt_text(tokenizer, instruction), add_special_tokens=False
    )["input_ids"]
    answer = tokenizer(response + "<|im_end|>", add_special_tokens=False)["input_ids"]
    return {
        "input_ids": prompt + answer,
        "labels": [-100] * len(prompt) + answer,
    }


@torch.no_grad()
def generate(model, tokenizer, instruction, max_new_tokens=384, system=SYSTEM_PROMPT):
    inputs = tokenizer(
        prompt_text(tokenizer, instruction, system),
        return_tensors="pt",
        add_special_tokens=False,
    ).to(model.device)
    output = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        eos_token_id=tokenizer.convert_tokens_to_ids("<|im_end|>"),
        pad_token_id=tokenizer.pad_token_id,
    )
    return tokenizer.decode(
        output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True
    ).strip()
