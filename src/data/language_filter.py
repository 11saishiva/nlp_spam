from langdetect import detect
from langdetect import DetectorFactory
import pandas as pd

DetectorFactory.seed = 42


class LanguageFilter:

    @staticmethod
    def is_english(text: str) -> bool:

        try:
            return detect(text) == "en"

        except Exception:
            return False

    def filter_dataframe(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:

        mask = df["message"].apply(self.is_english)

        df = df[mask].copy()

        df.reset_index(drop=True, inplace=True)

        return df