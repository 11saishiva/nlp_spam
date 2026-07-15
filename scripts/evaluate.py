import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

from tqdm import tqdm

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)


MODEL_PATH = "models/best_model"

TEST_PATH = "data/final/test.csv"

OUTPUT_DIR = Path("outputs")

METRIC_DIR = OUTPUT_DIR / "metrics"

PLOT_DIR = OUTPUT_DIR / "plots"


def main():

    METRIC_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading model...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_PATH
    )

    model.eval()

    df = pd.read_csv(TEST_PATH)

    texts = df["message"].tolist()

    labels = df["label"].tolist()

    predictions = []

    probabilities = []

    print("Running inference...")

    with torch.no_grad():

        for text in tqdm(texts):

            encoded = tokenizer(
                text,
                truncation=True,
                max_length=128,
                return_tensors="pt",
            )

            logits = model(**encoded).logits

            probs = torch.softmax(
                logits,
                dim=-1,
            )

            prediction = torch.argmax(
                probs,
                dim=-1,
            ).item()

            predictions.append(
                prediction
            )

            probabilities.append(
                probs[0][1].item()
            )

    accuracy = accuracy_score(
        labels,
        predictions,
    )

    precision = precision_score(
        labels,
        predictions,
    )

    recall = recall_score(
        labels,
        predictions,
    )

    f1 = f1_score(
        labels,
        predictions,
    )

    roc_auc = roc_auc_score(
        labels,
        probabilities,
    )

    metrics = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
    }

    print()

    print(metrics)

    with open(
        METRIC_DIR / "test_metrics.json",
        "w",
    ) as f:

        json.dump(
            metrics,
            f,
            indent=4,
        )

    report = classification_report(
        labels,
        predictions,
    )

    with open(
        METRIC_DIR / "classification_report.txt",
        "w",
    ) as f:

        f.write(report)

    cm = confusion_matrix(
        labels,
        predictions,
    )

    plt.figure(figsize=(6, 6))

    plt.imshow(cm)

    plt.title("Confusion Matrix")

    plt.xlabel("Predicted")

    plt.ylabel("True")

    plt.xticks([0, 1], ["SAFE", "SCAM"])

    plt.yticks([0, 1], ["SAFE", "SCAM"])

    for i in range(2):
        for j in range(2):

            plt.text(
                j,
                i,
                cm[i, j],
                ha="center",
                va="center",
                fontsize=14,
            )

    plt.colorbar()

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "confusion_matrix.png",
        dpi=300,
    )

    print("\nEvaluation completed.")

    print(
        f"Results saved to {OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()