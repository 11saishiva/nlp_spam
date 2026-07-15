from src.config.config import config

from src.models.dataset import DatasetBuilder
from src.models.tokenizer import TokenizerBuilder
from src.models.classifier import SpamClassifier

from src.engine.trainer import TrainerEngine


def main():

    print("Loading dataset...")

    dataset = DatasetBuilder(
        config.paths.final_data
    ).build()

    print("Loading tokenizer...")

    tokenizer_builder = TokenizerBuilder(
        config.model.architecture,
        config.model.max_length,
    )

    tokenizer = tokenizer_builder.tokenizer

    dataset = dataset.map(
        tokenizer_builder.tokenize,
        batched=True,
        remove_columns=["message"]
    )

    dataset = dataset.remove_columns(
        [
            "source",
            "category",
        ]
    )
    dataset = dataset.rename_column(
        "label",
        "labels",
    )

    dataset.set_format(
        type="torch",
        columns=[
            "input_ids",
            "attention_mask",
            "labels",
        ],
    )

    print("Loading model...")

    model = SpamClassifier(
        config.model.architecture,
    ).model

    trainer = TrainerEngine(
        model=model,
        tokenizer=tokenizer,
        dataset=dataset,
    )

    trainer.train()

    print("Training completed.")


if __name__ == "__main__":
    main()