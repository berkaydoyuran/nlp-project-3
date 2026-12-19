"""Reconstruct every request from disk and recalculate the reported metrics."""
import hashlib
import random
import json
import pandas as pd
from data_preparation import load_chunks
from model_config import (
    OUTPUT_DIR, PROCESSED_DIR, NUM_CTX, MAIN_SIZES, PRELIMINARY_SIZES,
    MAP_LIMIT, FINAL_LIMIT, BASELINE_SIZE, MODEL, OPTIONS
)
from data_preparation import (
    load_data, count_tokens, split_document, get_introduction, TOKENIZER
)
from summarization import build_prompt, MAP_PROMPT, FINAL_PROMPT
from evaluation import score


def check_call(row, source, stage, index):
    instruction = MAP_PROMPT if stage == "map" else FINAL_PROMPT
    limit = MAP_LIMIT if stage == "map" else FINAL_LIMIT
    tokens = count_tokens(build_prompt(instruction, source))
    assert row.stage == stage and row.chunk_id == index
    assert row.input_tokens == count_tokens(source)
    assert row.prompt_tokens == row.ollama_tokens == tokens
    assert 0 < row.output_tokens <= limit and tokens + limit <= NUM_CTX
    assert row.done_reason == "stop" and row.summary.strip() and row.duration > 0


def validate(name, document, reference, sizes):
    directory = OUTPUT_DIR / name
    meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    assert meta["source_sha256"] == hashlib.sha256(document.encode()).hexdigest()
    assert meta["reference_sha256"] == hashlib.sha256(reference.encode()).hexdigest()
    assert meta["document_tokens"] == count_tokens(document)
    assert meta["chunk_sizes"] == sizes and meta["options"] == OPTIONS
    assert meta["map_prompt"] == MAP_PROMPT and meta["final_prompt"] == FINAL_PROMPT
    assert meta["map_limit"] == MAP_LIMIT and meta["final_limit"] == FINAL_LIMIT
    assert meta["model"] == MODEL and meta["model_context"] >= NUM_CTX
    assert meta["quantization"] and meta["ollama"] and meta["digest"]
    results = pd.read_csv(directory / "results.csv", keep_default_na=False)
    scores = pd.read_csv(directory / "metrics.csv").set_index("chunk_size")
    expected = sizes + ([BASELINE_SIZE] if name == "main" else [])
    assert list(scores.index) == expected
    assert results.chunk_size.unique().tolist() == expected

    for size in expected:
        rows = results[results.chunk_size == size]
        final = rows.iloc[-1]
        if size == BASELINE_SIZE:
            ids = TOKENIZER.encode(document, add_special_tokens=False).ids
            source = TOKENIZER.decode(ids[:size])
            assert len(rows) == 1 and len(ids) > NUM_CTX and document.startswith(source)
            check_call(final, source, "baseline", 0)
        else:
            chunks = load_chunks(f"{name}.csv", document, sizes)[size]
            assert chunks == split_document(document, size)
            assert len(chunks) >= 3 and len(rows) == len(chunks) + 1
            assert "\n\n".join(chunks) == document
            for i, chunk in enumerate(chunks):
                assert 0 < count_tokens(chunk) <= size
                check_call(rows.iloc[i], chunk, "map", i + 1)
            source = "\n\n".join(rows.iloc[:-1].summary)
            check_call(final, source, "reduce", 0)

        saved = scores.loc[size]
        assert saved.method == final.stage and saved.chunks == len(rows) - 1
        assert abs(saved.seconds - rows.duration.sum()) < 0.001
        for key, value in score(reference, final.summary).items():
            assert saved[key] == value
    print(f"PASS | {name} | {len(results)} calls | source, prompts, budgets and ROUGE")


def validate_shuffle(reference):
    folder = OUTPUT_DIR / "main"
    path = folder / "shuffle.json"
    if not path.exists():
        print("Optional shuffle experiment has not been run.")
        return
    saved = json.loads(path.read_text(encoding="utf-8"))
    results = pd.read_csv(folder / "results.csv")
    group = results[results.chunk_size == MAIN_SIZES[0]]
    maps = group[group.stage == "map"].set_index("chunk_id")
    order = list(maps.index)
    random.Random(OPTIONS["seed"]).shuffle(order)
    assert saved["order"] == order
    source = "\n\n".join(maps.loc[order, "summary"])
    row = pd.Series(saved["shuffled_result"])
    check_call(row, source, "reduce", 0)
    assert saved["original_scores"] == score(reference, group.iloc[-1].summary)
    assert saved["shuffled_scores"] == score(reference, row.summary)
    print("PASS | shuffled Reduce | order, prompt budget and ROUGE")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run validation without -O.")
    document, reference = load_data()
    validate("main", document, reference, MAIN_SIZES)
    validate("preliminary", get_introduction(document), reference, PRELIMINARY_SIZES)
    validate_shuffle(reference)
