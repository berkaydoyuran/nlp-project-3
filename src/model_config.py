from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR = BASE_DIR / "outputs"

MODEL = "qwen3:4b-instruct"
NUM_CTX = 2048
MAP_LIMIT = 144
FINAL_LIMIT = 288
BASELINE_SIZE = 1664
MAIN_SIZES = [1400, 960]
PRELIMINARY_SIZES = [600, 400]

OPTIONS = {
    "num_ctx": NUM_CTX,
    "seed": 42,
    "temperature": 0.0,
    "top_k": 20,
    "top_p": 0.95,
    "repeat_penalty": 1.05,
    "repeat_last_n": 64,
    "stop": ["<|im_start|>", "<|im_end|>"]
}
