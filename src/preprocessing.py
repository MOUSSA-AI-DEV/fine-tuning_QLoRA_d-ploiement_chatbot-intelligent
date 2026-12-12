import os
import re
import pandas as pd

from config import DATA_PATH, DATASET_NAME, SYSTEM_PROMPT
from src.data import load_raw_dataset


def clean_text(text):
    """Normalize whitespace while preserving casing and {{...}} placeholders."""
    text = str(text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def to_example(row, system_prompt=SYSTEM_PROMPT):
    """Format a cleaned row into conversational prompt/completion structure."""
    prompt_text = system_prompt.strip()
    return {
        "prompt": [
            {"role": "system", "content": prompt_text},
            {"role": "user", "content": row["instruction"]},
        ],
        "completion": [
            {"role": "assistant", "content": row["response"]},
        ],
    }


def clean_dataframe(df, deduplicate_instructions=False):
    """Drop invalid rows, normalize whitespace, and deduplicate without losing placeholders."""
    required_columns = ["instruction", "response"]
    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}")

    invalid_tokens = {"nan", "none", "null", "n/a"}
    cleaned = df.dropna(subset=required_columns).copy()
    for col in required_columns:
        cleaned = cleaned[
            cleaned[col].map(
                lambda x: isinstance(x, str)
                and bool(x.strip())
                and x.strip().lower() not in invalid_tokens
            )
        ].copy()
        cleaned[col] = cleaned[col].apply(clean_text)

    cleaned = cleaned.drop_duplicates(subset=["instruction", "response"]).copy()
    if deduplicate_instructions:
        cleaned["_key"] = cleaned["instruction"].map(lambda x: " ".join(x.casefold().split()))
        cleaned = cleaned.drop_duplicates("_key").drop(columns="_key")

    return cleaned.reset_index(drop=True)


def preprocess_data(df, system_prompt=SYSTEM_PROMPT, deduplicate_instructions=False):
    """Clean dataset and format rows into prompt/completion records."""
    cleaned = clean_dataframe(df, deduplicate_instructions=deduplicate_instructions)
    records = [to_example(row, system_prompt=system_prompt) for row in cleaned.to_dict("records")]
    return pd.DataFrame(records, columns=["prompt", "completion"])


def save_data(df, output_path=DATA_PATH):
    """Save preprocessed records to JSON."""
    parent = os.path.dirname(output_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    df.to_json(
        output_path,
        orient="records",
        indent=2,
        force_ascii=False,
    )
    print(f"Dataset saved: {output_path} ({len(df)} examples)")


if __name__ == "__main__":
    raw_df = load_raw_dataset(DATASET_NAME, split="train")
    processed_df = preprocess_data(raw_df, deduplicate_instructions=True)
    save_data(processed_df, DATA_PATH)
