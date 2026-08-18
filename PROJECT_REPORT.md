# QLoRA Customer Support LLM — Technical Project Report

## 1. Project Overview

This project fine-tunes **Qwen2.5-3B-Instruct** for domain-specific customer-support dialogue using **QLoRA/LoRA, PEFT, 4-bit NF4 quantization, BF16 mixed precision, and PyTorch**.

The implementation is designed for efficient LLM adaptation on an **NVIDIA Tesla T4 GPU**, updating only a small fraction of the base model parameters.

## 2. Dataset

The dataset contains **26,872 customer-support conversations**:

| Split | Examples |
|---|---:|
| Train | 21,497 |
| Validation | 2,687 |
| Test | 2,688 |
| Total | 26,872 |

Each example contains:

- `instruction`
- `response`
- `category`
- `intent`

The training script is configured to use the complete **21,497-example training split**.

## 3. Model

**Base model:** Qwen2.5-3B-Instruct

The model is loaded using:

- 4-bit quantization
- NF4 quantization
- Double quantization
- BF16 computation
- Automatic GPU device mapping

This reduces the memory footprint compared with full-precision model loading.

## 4. LoRA / PEFT Configuration

LoRA is applied to the attention and feed-forward projection modules:

- `q_proj`
- `k_proj`
- `v_proj`
- `o_proj`
- `gate_proj`
- `up_proj`
- `down_proj`

Configuration:

- Rank: 16
- Alpha: 32
- Dropout: 0.05
- Bias: none

The configured model has:

**29,933,568 trainable parameters / 3,115,872,256 total parameters = ~0.96% trainable.**

Thus, the project performs parameter-efficient adaptation rather than full-model fine-tuning.

## 5. End-to-End Fine-Tuning Pipeline

The pipeline covers:

1. JSONL dataset loading
2. Instruction-response preprocessing
3. Qwen chat-template formatting
4. Tokenization and truncation
5. 4-bit quantized model loading
6. LoRA/PEFT preparation
7. QLoRA training
8. Checkpoint persistence
9. Final adapter persistence
10. Artifact verification

## 6. Training Optimization

The training implementation uses:

- Gradient checkpointing
- Gradient accumulation
- BF16 mixed precision
- 8-bit paged AdamW
- Cosine learning-rate scheduling
- Warmup steps
- 4-bit NF4 quantization
- LoRA parameter-efficient fine-tuning

These techniques reduce GPU memory requirements and computational cost while adapting the model using approximately **1% of its parameters**.

## 7. Hardware

Target training hardware:

**NVIDIA Tesla T4 GPU**

The combination of 4-bit quantization, LoRA, gradient checkpointing, BF16, and 8-bit optimization is intended to make the 3B-parameter model practical on constrained GPU hardware.

## 8. Checkpointing and Model Persistence

The Trainer periodically saves recovery checkpoints under:

`/kaggle/working/qwen-customer-support/`

The final LoRA adapter and tokenizer are saved under:

`/kaggle/working/qwen-customer-support-final/`

The script explicitly verifies the presence of:

`adapter_model.safetensors`

before considering the training artifact complete.

## 9. Evaluation

The project includes dedicated validation and test splits for evaluating instruction following, response relevance, customer-support consistency, intent-specific response quality, and base-vs-fine-tuned response quality.

## 10. Resume Alignment

The project supports the following resume claims:

- **Fine-tuned Qwen2.5-3B-Instruct on 21K+ customer-support conversations** — the training script uses the full 21,497-example training split.
- **QLoRA/LoRA, PEFT and 4-bit NF4 quantization** — implemented directly in the training script.
- **Fine-tuning pipeline for formatting, tokenization and checkpointing** — implemented end-to-end.
- **NVIDIA T4 GPU** — target hardware and compatible configuration.
- **Gradient checkpointing, 8-bit AdamW and cosine LR scheduling** — explicitly configured.
- **~1% of parameters** — approximately 0.96% are trainable under the LoRA configuration.

## 11. Project Scope

The implementation covers the complete QLoRA fine-tuning pipeline, including dataset preparation, model quantization, parameter-efficient adaptation, optimized training, checkpointing, and adapter persistence.
