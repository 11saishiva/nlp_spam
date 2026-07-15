import re

import ftfy
import pandas as pd
from bs4 import BeautifulSoup
from unidecode import unidecode


URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")

EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)

PHONE_PATTERN = re.compile(
    r"\+?\d[\d\s\-()]{7,}\d"
)

WHITESPACE_PATTERN = re.compile(r"\s+")


class DataCleaner:

    @staticmethod
    def clean_text(text: str) -> str:

        if pd.isna(text):
            return ""

        text = str(text)

        text = ftfy.fix_text(text)

        text = unidecode(text)

        text = BeautifulSoup(text, "html.parser").get_text(" ")

        text = URL_PATTERN.sub("[URL]", text)

        text = EMAIL_PATTERN.sub("[EMAIL]", text)

        text = PHONE_PATTERN.sub("[PHONE]", text)

        text = WHITESPACE_PATTERN.sub(" ", text)

        return text.strip()

    def clean_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:

        df = df.copy()

        df["message"] = df["message"].apply(self.clean_text)

        df = df.dropna(subset=["message", "label"])

        # Remove empty
        df = df[df["message"].str.len() > 0]

        # Remove very short messages
        df = df[df["message"].str.len() >= 5]

        # Remove extremely long messages
        df = df[df["message"].str.len() <= 5000]

        df = df.drop_duplicates(subset=["message"])

        df.reset_index(drop=True, inplace=True)

        return df