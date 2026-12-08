import os
import socket
import pandas as pd
from datasets import DownloadMode, load_dataset

from config import DATASET_NAME


def _is_hf_reachable(timeout=2.0):
    """Return True if huggingface.co is reachable over the network."""
    try:
        with socket.create_connection(("huggingface.co", 443), timeout=timeout):
            return True
    except OSError:
        return False


def load_raw_dataset(dataset_name=DATASET_NAME, split="train"):
    """Load raw Hugging Face dataset as a pandas DataFrame, using local cache when offline."""
    if not _is_hf_reachable():
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"

    ds = load_dataset(
        dataset_name,
        split=split,
        download_mode=DownloadMode.REUSE_DATASET_IF_EXISTS,
    )
    return ds.to_pandas()


def load_data(path):
    """Load a JSON dataset from disk."""
    return pd.read_json(path)


def display_data(df):
    """Print dataset overview: shape, columns, missing values, duplicates, and sample rows."""
    print("Dataset shape:", df.shape)
    print("\nColumns:", df.columns.tolist())
    print("\nMissing values:")
    print(df.isnull().sum())
    print("\nExact row duplicates:", df.duplicated().sum())
    if {"instruction", "response"}.issubset(df.columns):
        print(
            "Duplicates on (instruction, response):",
            df.duplicated(subset=["instruction", "response"]).sum(),
        )
    print("\nFirst examples:")
    print(df.head())
