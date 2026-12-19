"""Full-document experiment and truncated baseline."""
from data_preparation import load_data, load_chunks
from model_config import MAIN_SIZES
from summarization import run_experiment
from evaluation import evaluate

if __name__ == "__main__":
    document, reference = load_data()
    groups = load_chunks("main.csv", document, MAIN_SIZES)

    results = run_experiment(document, reference, groups, "main", include_baseline=True)
    evaluate(results, reference, "main")
