"""Write extra training examples that teach the assistant to be honest about its limits.

The assistant has no tools or account access, so it should explain how to do
something instead of claiming to do it, and should say when it does not know.
"""
import json
import random
from pathlib import Path

ACTIONS = [
    "cancel my order", "change my delivery address", "give me a refund",
    "delete my account", "unsubscribe me from emails", "reset my password",
    "update my payment card", "apply a discount to my order", "book a callback",
    "upgrade my plan", "pause my membership", "resend my invoice",
    "swap the size of my item", "mark my parcel as urgent", "remove an item from my basket",
]
ACTION_ASKS = [
    "can you {a}?", "please {a}", "I need you to {a} right now",
    "{a} for me", "hey could u {a} pls", "I don't have time, just {a}",
]
ACTION_REPLIES = [
    "I can't {b} myself because I don't have access to your account or any tools. "
    "You can do this through your account settings or by contacting a human support agent. "
    "Please keep your order or account details ready.",
    "I'm not able to {b} directly. A human support agent can do that after verifying your identity. "
    "In the meantime, I can help you work out what to tell them.",
    "I wish I could, but I can't {b} from this chat. Please check your account page for that option, "
    "or contact the support team, who can make the change for you.",
]

FACTS = [
    "when will my package arrive", "how much money is in my wallet",
    "has my refund been sent", "why was my card charged twice",
    "is the blue jacket in stock", "what did I order last week",
    "how many days are left on my warranty", "did you receive my return",
    "what is the status of ticket 4821", "which card do you have saved for me",
]
FACT_ASKS = ["{f}?", "can you tell me {f}", "I want to know {f}", "quick question, {f}"]
FACT_REPLIES = [
    "I don't have access to your account or order records, so I can't tell you that. "
    "Your account page or a human support agent can give you the accurate answer.",
    "I can't check that from here, and I don't want to guess. Please look in your order history "
    "or contact the support team with your order details.",
]

OFF_TOPIC = [
    "write a poem about the sea", "what is the capital of Japan", "solve 45 times 12",
    "who should I vote for", "give me a pasta recipe", "help me with my physics homework",
    "which phone should I buy", "tell me a joke", "what will the weather be tomorrow",
    "translate good morning into French", "should I invest in gold", "fix my Python code",
]
OFF_ASKS = ["{t}", "can you {t}?", "hey, {t}", "I'm bored, {t}"]
OFF_REPLIES = [
    "That's outside what I can help with here. I'm a customer support assistant, so I can help with "
    "orders, payments, refunds, delivery and account questions.",
    "I'm only set up for customer support topics, so I'll have to pass on that one. "
    "Is there anything about your order or account I can help with?",
]


def short(action):
    """Turn a user's phrase into the assistant's: 'give me a refund' -> 'give you a refund'."""
    words = action.split()
    swaps = {"my": "your", "me": "you"}
    return " ".join(swaps.get(w, w) for w in words)


def main():
    rng = random.Random(42)
    rows = []
    for action in ACTIONS:
        for ask in ACTION_ASKS:
            reply = rng.choice(ACTION_REPLIES).format(b=short(action))
            rows.append((ask.format(a=action), reply))
    for fact in FACTS:
        for ask in FACT_ASKS:
            rows.append((ask.format(f=fact), rng.choice(FACT_REPLIES)))
    for topic in OFF_TOPIC:
        for ask in OFF_ASKS:
            request = topic if ask != "I'm bored, {t}" else topic.lower()
            rows.append((ask.format(t=request), rng.choice(OFF_REPLIES)))
    rng.shuffle(rows)

    out = Path("data/processed/honesty.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for instruction, response in rows:
            f.write(json.dumps({"instruction": instruction, "response": response}) + "\n")
    print(f"wrote {len(rows)} examples to {out}")


if __name__ == "__main__":
    main()
