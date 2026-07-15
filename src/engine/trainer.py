from transformers import (
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
    DataCollatorWithPadding,
)

from src.utils.metrics import compute_metrics
from transformers import DataCollatorWithPadding

class TrainerEngine:

    def __init__(
        self,
        model,
        tokenizer,
        dataset,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.dataset = dataset

    def train(self):

        data_collator = DataCollatorWithPadding(
            tokenizer=self.tokenizer
        )

        training_args = TrainingArguments(
            output_dir="outputs/checkpoints",

            eval_strategy="epoch",
            save_strategy="epoch",

            logging_strategy="steps",
            logging_steps=100,

            learning_rate=2e-5,

            per_device_train_batch_size=16,
            per_device_eval_batch_size=16,

            num_train_epochs=5,

            weight_decay=0.01,

            load_best_model_at_end=True,

            metric_for_best_model="f1",

            greater_is_better=True,

            report_to="none",
        )

        trainer = Trainer(
            model=self.model,
            args=training_args,

            train_dataset=self.dataset["train"],
            eval_dataset=self.dataset["validation"],

            data_collator=data_collator,

            compute_metrics=compute_metrics,

            callbacks=[
                EarlyStoppingCallback(
                    early_stopping_patience=2
                )
            ],
        )

        trainer.train()

        trainer.save_model("models/best_model")

        self.tokenizer.save_pretrained(
            "models/best_model"
        )

        return trainer