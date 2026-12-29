"""Small Gradio chat demo for the fine-tuned adapter."""
import argparse

import gradio as gr
from peft import PeftModel

from common import generate, load_base_model, load_tokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", default="outputs/adapter")
    parser.add_argument("--share", action="store_true", help="public link (for Kaggle/Colab)")
    args = parser.parse_args()

    tokenizer = load_tokenizer()
    model = PeftModel.from_pretrained(load_base_model(), args.adapter)
    model.eval()

    gr.Interface(
        fn=lambda question: generate(model, tokenizer, question),
        inputs=gr.Textbox(label="Customer message", lines=3),
        outputs=gr.Textbox(label="Assistant reply", lines=10),
        title="Customer Support Assistant (Qwen2.5-3B + QLoRA)",
        description="Each message is answered on its own. Placeholders such as "
        "{{Order Number}} come from the training data.",
        examples=[["I want to cancel my order"], ["how do I track my refund?"]],
        cache_examples=False,
    ).launch(share=args.share)


if __name__ == "__main__":
    main()
