import argparse
import os
import sys

if __package__ is None or __package__ == "":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from configs.config import (
    FALLBACK_MODEL_NAME,
    HF_TOKEN,
    MAX_NEW_TOKENS,
    MODEL_NAME,
    TEMPERATURES,
)
from configs.system_prompt import SYSTEM_PROMPT


def load_model(model_name=MODEL_NAME, token=HF_TOKEN):
    """Load tokenizer and causal LM from Hugging Face."""
    tokenizer = AutoTokenizer.from_pretrained(model_name, token=token)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        token=token,
        torch_dtype="auto",
        device_map="auto",
    )
    model.eval()
    return tokenizer, model


def generate_response(
    question,
    tokenizer,
    model,
    temperature=0.7,
    max_new_tokens=MAX_NEW_TOKENS,
):
    """Generate an assistant response using the project's chat template and SYSTEM_PROMPT."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT.strip()},
        {"role": "user", "content": question},
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )

    inputs = {key: value.to(model.device) for key, value in inputs.items()}

    do_sample = temperature > 0.0
    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = 0.9

    with torch.no_grad():
        outputs = model.generate(**inputs, **gen_kwargs)

    generated_tokens = outputs[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(generated_tokens, skip_special_tokens=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Test Hugging Face LLM generation across multiple temperatures (M4)."
    )
    parser.add_argument("--model", default=MODEL_NAME, help="Hugging Face model ID.")
    parser.add_argument(
        "--fallback",
        action="store_true",
        help=f"Use ungated fallback model ({FALLBACK_MODEL_NAME}) if Llama access is not ready.",
    )
    parser.add_argument(
        "--question",
        default="I want to cancel my order {{Order Number}}.",
        help="Customer support prompt to test.",
    )
    args = parser.parse_args()

    target_model = FALLBACK_MODEL_NAME if args.fallback else args.model
    print(f"Loading model: {target_model}")
    tokenizer, model = load_model(model_name=target_model)

    print(f"Question: {args.question}")
    for temperature in TEMPERATURES:
        response = generate_response(
            args.question,
            tokenizer,
            model,
            temperature=temperature,
        )
        print("\n" + "=" * 60)
        print(f"Temperature: {temperature}")
        print(f"Response: {response}")
