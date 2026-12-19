"""ROUGE F1 on a 0-100 scale, with English stemming."""
import pandas as pd
from rouge_score import rouge_scorer

from model_config import OUTPUT_DIR

SCORER = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)


def score(reference, summary):
    scores = SCORER.score(reference, summary)
    return {key: round(value.fmeasure * 100, 3) for key, value in scores.items()}


def evaluate(results, reference, name):
    """Accumulate Map times until each final summary is reached."""
    rows = []
    seconds = 0
    chunks = 0
    for row in results.itertuples():
        seconds += row.duration
        if row.stage == "map":
            chunks += 1
            continue

        if row.stage == "reduce" and chunks < 3:
            raise ValueError("Missing Map outputs.")
        if row.stage == "baseline" and chunks:
            raise ValueError("Missing Reduce output.")

        rows.append({
            "method": row.stage,
            "chunk_size": row.chunk_size,
            "chunks": chunks,
            **score(reference, row.summary),
            "seconds": round(seconds, 3)
        })
        seconds = 0
        chunks = 0

    if chunks or not rows:
        raise ValueError("Incomplete experiment.")
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUTPUT_DIR / name / "metrics.csv", index=False)
    print(metrics.to_string(index=False))
    return metrics
