from pathlib import Path

import pandas as pd

from src.config.constants import (
    SAFE,
    SCAM,
    FINAL_COLUMNS,
)

from .base_loader import BaseLoader


class FinancialLoader(BaseLoader):

    SOURCE = "financial_scam"

    def __init__(self, csv_path: Path):
        super().__init__(csv_path)

    def load(self) -> pd.DataFrame:

        df = pd.read_csv(self.csv_path)

        df = df.rename(
            columns={
                "message": "message",
                "label": "label",
            }
        )

        df["label"] = (
            df["label"]
            .astype(str)
            .str.lower()
            .map(
                {
                    "ham": 0,
                    "scam": 1,
                }
            )
        )

        df["source"] = self.SOURCE

        df["category"] = "financial"

        return df[FINAL_COLUMNS]