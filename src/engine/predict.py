import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)


class Predictor:

    def __init__(
        self,
        model_path="models/best_model",
    ):

        self.tokenizer = (
            AutoTokenizer.from_pretrained(
                model_path
            )
        )

        self.model = (
            AutoModelForSequenceClassification
            .from_pretrained(
                model_path
            )
        )

        self.model.eval()

    def predict(
        self,
        text: str,
    ):

        encoded = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=128,
        )

        with torch.no_grad():

            logits = self.model(
                **encoded
            ).logits

        probabilities = torch.softmax(
            logits,
            dim=-1,
        )

        confidence, prediction = torch.max(
            probabilities,
            dim=1,
        )

        label = (
            "SAFE"
            if prediction.item() == 0
            else "SCAM"
        )

        return (
            label,
            float(confidence),
        )