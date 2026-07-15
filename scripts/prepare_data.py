from pathlib import Path

from src.data.cleaner import DataCleaner
from src.data.language_filter import LanguageFilter
from src.data.merger import DatasetMerger
from src.data.splitter import DatasetSplitter


def main():

    merger = DatasetMerger(

        sms_path="data/raw/sms_spam/spam.csv",

        financial_path="data/raw/financial_scam/financial_scam.csv",

        phishing_path="data/raw/phishing_email/phishing_email.csv",

        adversarial_path="data/raw/adversarial/adversarial.csv",
    )

    df = merger.load_all()

    merger.summary(df)

    cleaner = DataCleaner()

    df = cleaner.clean_dataframe(df)

    print(f"\nAfter Cleaning : {len(df)}")

    language_filter = LanguageFilter()

    df = language_filter.filter_dataframe(df)

    print(f"After English Filter : {len(df)}")

    splitter = DatasetSplitter()

    splitter.split(
        df,
        Path("data/final"),
    )


if __name__ == "__main__":
    main()