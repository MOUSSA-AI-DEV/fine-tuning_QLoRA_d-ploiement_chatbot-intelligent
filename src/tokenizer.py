import argparse
import os
import sys

if __package__ is None or __package__ == "":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import AutoTokenizer
from configs.config import FALLBACK_MODEL_NAME, HF_TOKEN, MODEL_NAME, SYSTEM_PROMPT


DEFAULT_SENTENCES = [
    "Hello, how can I help you?",
    "I want to cancel my order {{Order Number}}.",
    "Where is my package?",
    "I need a refund for my last purchase.",
    "Thank you for your assistance.",
]


def load_tokenizer(model_name=MODEL_NAME, token=HF_TOKEN):
    """Load Hugging Face AutoTokenizer for the configured model."""
    return AutoTokenizer.from_pretrained(model_name, token=token)


def test_tokenizer(model_name=MODEL_NAME, sentences=None):
    """Tokenize 5 test sentences and display tokens, token IDs, counts, and chat template."""
    sentences = sentences or DEFAULT_SENTENCES
    print(f"Loading tokenizer: {model_name}")
    tokenizer = load_tokenizer(model_name=model_name)

    print(
        f"Vocab size: {tokenizer.vocab_size} | "
        f"BOS: {tokenizer.bos_token} ({tokenizer.bos_token_id}) | "
        f"EOS: {tokenizer.eos_token} ({tokenizer.eos_token_id}) | "
        f"PAD: {tokenizer.pad_token}"
    )
    print("=" * 60)

    for idx, sentence in enumerate(sentences, start=1):
        tokens = tokenizer.tokenize(sentence)
        token_ids = tokenizer.encode(sentence, add_special_tokens=True)

        print(f"\n[{idx}] Sentence: {sentence}")
        print("Tokens:", tokens)
        print("Token IDs:", token_ids)
        print("Token count:", len(token_ids))
        print("-" * 60)

    if getattr(tokenizer, "chat_template", None):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT.strip()},
            {"role": "user", "content": sentences[1]},
        ]
        formatted = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        encoded = tokenizer(formatted, return_tensors=None)
        print("\nChat template preview (first 300 chars):")
        print(formatted[:300])
        print("Formatted token count:", len(encoded["input_ids"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test tokenizer on 5 sentences (M2).")
    parser.add_argument("--model", default=MODEL_NAME, help="Hugging Face model ID.")
    parser.add_argument(
        "--fallback",
        action="store_true",
        help=f"Use ungated fallback model ({FALLBACK_MODEL_NAME}) if Llama access is not ready.",
    )
    args = parser.parse_args()
    target_model = FALLBACK_MODEL_NAME if args.fallback else args.model
    test_tokenizer(model_name=target_model)
