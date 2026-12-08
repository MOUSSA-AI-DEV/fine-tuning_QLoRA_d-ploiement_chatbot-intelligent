import os

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


SYSTEM_PROMPT = """You are a helpful customer support assistant.

Your responsibilities:
- Understand customer questions clearly.
- Provide clear, polite, and accurate answers.
- Help customers solve their problems step by step.
- Preserve placeholders such as {{Order Number}} when used in templates.
- Never invent order details, account information, or policies you do not have."""

DATASET_NAME = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
DATA_PATH = "data/processed/cleaned_dataset.json"

MODEL_NAME = os.getenv("MODEL_NAME", "meta-llama/Llama-3.2-1B-Instruct")
FALLBACK_MODEL_NAME = os.getenv("FALLBACK_MODEL_NAME", "Qwen/Qwen2.5-0.5B-Instruct")
HF_TOKEN = os.getenv("HF_TOKEN")

SEED = 42
MAX_LENGTH = 512
BATCH_SIZE = 8
LEARNING_RATE = 2e-5
EPOCHS = 3
MAX_NEW_TOKENS = 150
TEMPERATURES = [0.2, 0.7, 1.0]
