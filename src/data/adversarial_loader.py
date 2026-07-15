from pathlib import Path

import pandas as pd

from src.config.constants import (
    SAFE,
    SCAM,
    FINAL_COLUMNS,
)

from .base_loader import BaseLoader


class AdversarialLoader(BaseLoader):

    SOURCE = "adversarial"

    def __init__(self, csv_path: Path):
        super().__init__(csv_path)

    def load(self) -> pd.DataFrame:

        df = pd.read_csv(self.csv_path)

        df = df.rename(
            columns={
                "Text": "message",
                "Label": "category",
                "Type": "label",
            }
        )

        df["category"] = (
            df["category"]
            .fillna("general")
            .astype(str)
            .str.strip()
            .str.lower()
        )

        df["label"] = df["label"].map(
            {
                -1: 0,
                0: 1,
                1: 1,
                "-1": 0,
                "0": 1,
                "1": 1,
            }
        )

        df["source"] = self.SOURCE

        return df[FINAL_COLUMNS]