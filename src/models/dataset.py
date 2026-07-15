from pathlib import Path

from datasets import Dataset, DatasetDict
import pandas as pd


class DatasetBuilder:

    def __init__(self, data_dir: Path):

        self.data_dir = Path(data_dir)

    def build(self) -> DatasetDict:

        train = pd.read_csv(self.data_dir / "train.csv")

        validation = pd.read_csv(
            self.data_dir / "validation.csv"
        )

        test = pd.read_csv(
            self.data_dir / "test.csv"
        )

        return DatasetDict(
            {
                "train": Dataset.from_pandas(
                    train,
                    preserve_index=False,
                ),
                "validation": Dataset.from_pandas(
                    validation,
                    preserve_index=False,
                ),
                "test": Dataset.from_pandas(
                    test,
                    preserve_index=False,
                ),
            }
        )