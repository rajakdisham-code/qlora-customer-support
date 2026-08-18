# QLoRA Customer Support LLM

## Overview

A domain-specific customer-support language model fine-tuning project built with **Qwen2.5-3B-Instruct**, **QLoRA/LoRA**, **PEFT**, and **4-bit NF4 quantization**.

The project adapts a 3B-parameter instruction-tuned LLM to customer-support conversations while updating only a small fraction of the model parameters, making the training workflow suitable for constrained GPU environments.

## Key Features

- Fine-tuning on **21K+ customer-support conversations**
- Qwen2.5-3B-Instruct as the base LLM
- QLoRA / LoRA parameter-efficient fine-tuning
- PEFT-based adapter training
- 4-bit **NF4** quantization with double quantization
- BF16 computation on NVIDIA T4
- Qwen chat-template based instruction formatting
- Batched tokenization with sequence truncation
- Gradient checkpointing for reduced memory usage
- 8-bit paged AdamW optimizer
- Cosine learning-rate scheduling with warmup
- Gradient accumulation for an increased effective batch size
- Step-based checkpointing and adapter persistence
- Lightweight LoRA adapter output instead of duplicating the full base model

## Architecture

```text
Customer Support JSONL Dataset
            │
            ▼
   Dataset Loading & Cleaning
            │
            ▼
 Instruction / Response Formatting
       Qwen Chat Template
            │
            ▼
        Tokenization
            │
            ▼
   Qwen2.5-3B-Instruct
      4-bit NF4 Loading
            │
            ▼
        PEFT / LoRA
            │
            ▼
   QLoRA Parameter-Efficient
          Training
            │
     ┌──────┴──────┐
     ▼             ▼
 Checkpoints    LoRA Adapter
                    │
                    ▼
             Customer Support
               Model Adapter
```

## Dataset

The project uses a customer-support dataset containing:

| Split | Samples |
|---|---:|
| Train | 21,497 |
| Validation | 2,687 |
| Test | 2,688 |
| **Total** | **26,872** |

Each record contains:

```text
instruction
response
category
intent
```

## Model

**Base model:** Qwen2.5-3B-Instruct

### Quantization

The base model is loaded with:

- 4-bit quantization
- NF4 quantization type
- Double quantization
- BF16 compute dtype

### LoRA Configuration

| Parameter | Value |
|---|---:|
| Rank (`r`) | 16 |
| Alpha | 32 |
| Dropout | 0.05 |
| Bias | None |
| Task | Causal LM |

LoRA is applied to:

```text
q_proj
k_proj
v_proj
o_proj
gate_proj
up_proj
down_proj
```

This results in approximately:

```text
Trainable parameters: 29,933,568
Total parameters:     3,115,872,256
Trainable ratio:      ~0.96%
```

## Training Optimization

The training pipeline combines several memory and compute optimizations:

- **QLoRA** — 4-bit quantized base model + LoRA adapters
- **Gradient checkpointing** — reduces activation memory
- **8-bit paged AdamW** — lowers optimizer-state memory
- **BF16** — efficient GPU computation
- **Gradient accumulation** — increases effective batch size
- **Cosine LR scheduling** — controlled learning-rate decay
- **Warmup** — stabilizes early optimization
- **Step checkpointing** — preserves recoverable training states

## Training Pipeline

The main training script performs the complete workflow:

1. Load train, validation, and test JSONL files
2. Load Qwen2.5-3B-Instruct tokenizer
3. Load the base model with 4-bit NF4 quantization
4. Prepare the quantized model for k-bit training
5. Attach LoRA adapters through PEFT
6. Convert customer-support records into Qwen chat format
7. Tokenize and truncate sequences
8. Build the causal-language-model data collator
9. Configure memory-efficient training
10. Train with Hugging Face Trainer
11. Save recovery checkpoints
12. Persist the final LoRA adapter and tokenizer
13. Verify the final adapter artifact

## Project Structure

```text
qlora-customer-support/
│
├── train_qlora.py
├── README.md
└── PROJECT_REPORT.md
```

## Technologies

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- PEFT
- BitsAndBytes
- QLoRA
- LoRA
- Qwen2.5-3B-Instruct
- CUDA
- BF16
- NF4
- NVIDIA Tesla T4

## Hardware

The pipeline is configured for an NVIDIA GPU environment and was developed around an **NVIDIA Tesla T4**.

The combination of quantization, LoRA, gradient checkpointing, and an 8-bit optimizer significantly reduces the memory requirements compared with full-parameter fine-tuning.

## Output

The training process produces a lightweight LoRA adapter that can be stored separately from the Qwen base model.

```text
qwen-customer-support/
└── checkpoint-*/

qwen-customer-support-final/
├── adapter_config.json
├── adapter_model.safetensors
└── tokenizer files
```

The adapter can subsequently be loaded together with the original Qwen2.5-3B-Instruct base model for customer-support inference.

## Reproducibility

The complete training configuration is contained in:

```text
train_qlora.py
```

The script defines the dataset path, model, quantization configuration, LoRA configuration, preprocessing pipeline, optimization settings, checkpointing, and final adapter saving in one place.

## Project Report

See [`PROJECT_REPORT.md`](PROJECT_REPORT.md) for the detailed technical report covering the dataset, architecture, parameter-efficient fine-tuning strategy, optimization techniques, and training pipeline.
