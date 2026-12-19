"""Live test on the same introduction with two chunk sizes."""
from data_preparation import load_data, get_introduction, load_chunks, count_tokens
from model_config import PRELIMINARY_SIZES, NUM_CTX
from summarization import run_experiment
from evaluation import evaluate

if __name__ == "__main__":
    document, reference = load_data()
    print("Full document:", count_tokens(document), "| num_ctx:", NUM_CTX)

    introduction = get_introduction(document)
    groups = load_chunks("preliminary.csv", introduction, PRELIMINARY_SIZES)
    results = run_experiment(introduction, reference, groups, "preliminary")

    print("The full abstract is a proxy reference for this excerpt.")
    evaluate(results, reference, "preliminary")
