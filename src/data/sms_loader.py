from pathlib import Path

import pandas as pd

from src.config.constants import (
    SAFE,
    SCAM,
    FINAL_COLUMNS,
)

from .base_loader import BaseLoader


class SMSLoader(BaseLoader):

    SOURCE = "sms_spam"

    def __init__(self, csv_path: Path):
        super().__init__(csv_path)

    def load(self) -> pd.DataFrame:

        df = pd.read_csv(self.csv_path)

        df = df.rename(
            columns={
                "text": "message",
                "target": "label",
            }
        )

        df["label"] = df["label"].map(
            {
                "ham": 0,
                "spam": 1,
            }
        )

        df["source"] = self.SOURCE

        df["category"] = "general"

        return df[FINAL_COLUMNS]