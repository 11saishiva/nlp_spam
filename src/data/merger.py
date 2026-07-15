from pathlib import Path

import pandas as pd

from src.data.sms_loader import SMSLoader
from src.data.financial_loader import FinancialLoader
from src.data.phishing_loader import PhishingLoader
from src.data.adversarial_loader import AdversarialLoader


class DatasetMerger:

    def __init__(
        self,
        sms_path: Path,
        financial_path: Path,
        phishing_path: Path,
        adversarial_path: Path,
    ):

        self.sms_path = sms_path
        self.financial_path = financial_path
        self.phishing_path = phishing_path
        self.adversarial_path = adversarial_path

    def load_all(self) -> pd.DataFrame:

        sms = SMSLoader(self.sms_path).load()

        financial = FinancialLoader(self.financial_path).load()

        phishing = PhishingLoader(self.phishing_path).load()

        adversarial = AdversarialLoader(self.adversarial_path).load()

        df = pd.concat(
            [
                sms,
                financial,
                phishing,
                adversarial,
            ],
            ignore_index=True,
        )

        return df

    @staticmethod
    def summary(df: pd.DataFrame):

        print("\n========== DATASET SUMMARY ==========\n")

        print(f"Total samples : {len(df)}")

        print("\nLabel Distribution\n")

        print(df["label"].value_counts())

        print("\nSource Distribution\n")

        print(df["source"].value_counts())

        print("\nCategory Distribution\n")

        print(df["category"].value_counts(dropna=False))