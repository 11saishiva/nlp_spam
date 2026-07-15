from pathlib import Path

from transformers import AutoModelForSequenceClassification


class SpamClassifier:

    def __init__(self, model_name: str):

        model_path = Path(model_name)

        # Loading an already-trained model
        if model_path.exists():
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_name
            )

        # Loading the pretrained DistilBERT model for training
        else:
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_name,
                num_labels=2,
            )