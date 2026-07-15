from pathlib import Path

import pandas as pd

from src.config.constants import (
    SAFE,
    SCAM,
    FINAL_COLUMNS,
)

from .base_loader import BaseLoader


class PhishingLoader(BaseLoader):

    SOURCE = "phishing_email"

    def __init__(self, csv_path: Path):
        super().__init__(csv_path)

    def load(self) -> pd.DataFrame:

        df = pd.read_csv(self.csv_path)

        df = df.rename(
            columns={
                "text_combined": "message",
                "label": "label",
            }
        )

        df["label"] = df["label"].map(
            {
                0: 0,
                1: 1,
                "0": 0,
                "1": 1,
            }
        )

        df["source"] = self.SOURCE

        df["category"] = "phishing"

        return df[FINAL_COLUMNS]