"""Small Gradio chat demo for the fine-tuned adapter."""
import argparse
import re

import gradio as gr
from peft import PeftModel

from common import generate, load_base_model, load_tokenizer

# Phrases where the model offers to act, although it has no tools or account access.
CLAIM = re.compile(
    r"\bI['’]m on it\b|\blet me\b|\b(provide|share|send|give|tell) me\b"
    r"|\bI(['’](ll|m)| will| can| am)\b[^.!?\n]{0,60}?"
    r"\b(assist|cancel|check|process|track|locate|investigat|updat|chang|delet|remov|refund|initiat|stop)",
    re.I,
)
NOTE = (
    "Note: I can't view your account or make changes from this chat. "
    "Please use your account page or contact a human support agent."
)


def add_warning(reply):
    return f"{reply}\n\n{NOTE}" if CLAIM.search(reply) else reply


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", default="outputs/adapter")
    parser.add_argument("--share", action="store_true", help="public link (for Kaggle/Colab)")
    args = parser.parse_args()

    tokenizer = load_tokenizer()
    model = PeftModel.from_pretrained(load_base_model(), args.adapter)
    model.eval()

    gr.Interface(
        fn=lambda question: add_warning(generate(model, tokenizer, question)),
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
