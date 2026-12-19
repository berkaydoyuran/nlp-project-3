"""Local Ollama inference with an explicit Qwen chat template."""
import json
import time
import hashlib
from importlib.metadata import version

import httpx
import pandas as pd

from model_config import (
    MODEL, NUM_CTX, OPTIONS, MAP_LIMIT, FINAL_LIMIT, OUTPUT_DIR, BASELINE_SIZE
)
from data_preparation import TOKENIZER, count_tokens

client = httpx.Client(base_url="http://127.0.0.1:11434/api/", trust_env=False, timeout=600)

MAP_PROMPT = (
    "Summarize this research passage in 45-60 English words. "
    "Preserve the task, key findings, conditions and important numbers where present. "
    "Use only the passage. Return only a concise paragraph."
)
FINAL_PROMPT = (
    "Write a standalone scientific abstract of about 130 English words from the "
    "material below. Explain the problem, tasks, main results and implications. "
    "Use only supported claims. Avoid repetition. Return only the abstract."
)


def build_prompt(instruction, text):
    # One user turn. raw=True prevents Ollama from adding another template.
    return f"<|im_start|>user\n{instruction}\n\n{text}<|im_end|>\n<|im_start|>assistant\n"


def get_metadata(document, reference):
    models = client.get("tags").raise_for_status().json()["models"]
    installed = next((m for m in models if m["name"] == MODEL), None)
    if installed is None:
        raise RuntimeError(f"Install the local model first: ollama pull {MODEL}")
    info = client.post("show", json={"model": MODEL}).raise_for_status().json()
    return {
        "ollama": client.get("version").raise_for_status().json()["version"],
        "model": MODEL, "digest": installed["digest"],
        "quantization": info["details"]["quantization_level"],
        "model_context": info["model_info"]["qwen3.context_length"],
        "options": OPTIONS, "map_limit": MAP_LIMIT, "final_limit": FINAL_LIMIT,
        "map_prompt": MAP_PROMPT, "final_prompt": FINAL_PROMPT,
        "document_tokens": count_tokens(document),
        "source_sha256": hashlib.sha256(document.encode()).hexdigest(),
        "reference_sha256": hashlib.sha256(reference.encode()).hexdigest(),
        "packages": {p: version(p) for p in ["httpx", "pandas", "rouge-score", "tokenizers"]}
    }


def generate(text, stage, size, index=0):
    is_map = stage == "map"
    limit = MAP_LIMIT if is_map else FINAL_LIMIT
    prompt = build_prompt(MAP_PROMPT if is_map else FINAL_PROMPT, text)
    tokens = count_tokens(prompt)
    if tokens + limit > NUM_CTX:
        raise ValueError(f"{stage}: context overflow. Use fewer or shorter summaries.")

    start = time.perf_counter()
    response = client.post("generate", json={
        "model": MODEL, "prompt": prompt, "raw": True, "stream": False,
        "options": {**OPTIONS, "num_predict": limit}
    }).raise_for_status().json()
    duration = time.perf_counter() - start

    summary = response["response"].strip()
    if response.get("done_reason") != "stop" or not summary:
        raise RuntimeError(f"{stage}: empty or unfinished output. Check num_predict.")
    if response["prompt_eval_count"] != tokens:
        raise ValueError(f"Tokenizer mismatch: local={tokens}, Ollama={response['prompt_eval_count']}")

    print(f"\n{stage.upper()} {index or ''} | {tokens} prompt tokens | {duration:.2f}s")
    print(summary, flush=True)
    return {
        "stage": stage, "chunk_size": size, "chunk_id": index,
        "input_tokens": count_tokens(text), "prompt_tokens": tokens,
        "ollama_tokens": response["prompt_eval_count"],
        "output_tokens": response["eval_count"], "done_reason": response["done_reason"],
        "duration": round(duration, 3), "summary": summary
    }


def map_reduce(chunks, size):
    rows = []
    for i, chunk in enumerate(chunks, start=1):
        print(f"\nChunk {i}/{len(chunks)} | limit {size}", flush=True)
        rows.append(generate(chunk, "map", size, i))

    combined = "\n\n".join(row["summary"] for row in rows)
    rows.append(generate(combined, "reduce", size))
    return rows


def truncated_baseline(document):
    """Use the same final prompt, but only the first part of the source."""
    ids = TOKENIZER.encode(document, add_special_tokens=False).ids
    beginning = TOKENIZER.decode(ids[:BASELINE_SIZE])
    if not document.startswith(beginning) or len(ids) <= BASELINE_SIZE:
        raise ValueError("The baseline must be a strict prefix of the source.")
    return generate(beginning, "baseline", BASELINE_SIZE)


def run_experiment(document, reference, groups, name, include_baseline=False):
    metadata = get_metadata(document, reference)
    metadata["chunk_sizes"] = list(groups)
    print("Model:", MODEL, metadata["quantization"], "| Ollama:", metadata["ollama"])
    print("Input:", count_tokens(document), "| num_ctx:", NUM_CTX, flush=True)

    rows = []
    for size, chunks in groups.items():
        rows.extend(map_reduce(chunks, size))
    if include_baseline:
        rows.append(truncated_baseline(document))

    directory = OUTPUT_DIR / name
    directory.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(rows)
    results.to_csv(directory / "results.csv", index=False)
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return results
