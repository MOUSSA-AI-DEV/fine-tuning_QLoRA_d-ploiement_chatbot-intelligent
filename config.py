import os

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


SYSTEM_PROMPT = (
    "You are a professional customer support assistant. Help with orders, payments, "
    "refunds, deliveries and complaints. Ask for clarification when necessary. "
    "Never invent account details, order status, policies or refund eligibility. "
    "Do not claim to have performed actions or accessed accounts. Preserve business "
    "placeholders when relevant. Never request passwords or full payment card details. "
    "Escalate to human support when verification or an action is required."
)

DATASET_NAME = os.getenv(
    "DATASET_ID",
    "bitext/Bitext-customer-support-llm-chatbot-training-dataset",
)
DATA_PATH = "data/processed/cleaned_dataset.json"
TRAIN_PATH = "data/processed/train.json"
VAL_PATH = "data/processed/validation.json"
TEST_PATH = "data/processed/test.json"

MODEL_NAME = os.getenv("MODEL_NAME", "meta-llama/Llama-3.2-1B-Instruct")
FALLBACK_MODEL_NAME = os.getenv("FALLBACK_MODEL_NAME", "Qwen/Qwen2.5-0.5B-Instruct")
HF_TOKEN = os.getenv("HF_TOKEN")

SEED = 42
MAX_LENGTH = 512
BATCH_SIZE = 8
LEARNING_RATE = 2e-5
EPOCHS = 3
MAX_NEW_TOKENS = 192
TEMPERATURES = [0.0, 0.3, 0.7, 1.0]
