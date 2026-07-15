from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


class DatasetSplitter:

    def split(
        self,
        df: pd.DataFrame,
        output_dir: Path,
    ):

        train_df, temp_df = train_test_split(
            df,
            test_size=0.30,
            stratify=df["label"],
            random_state=42,
        )

        val_df, test_df = train_test_split(
            temp_df,
            test_size=0.50,
            stratify=temp_df["label"],
            random_state=42,
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        train_df.to_csv(
            output_dir / "train.csv",
            index=False,
        )

        val_df.to_csv(
            output_dir / "validation.csv",
            index=False,
        )

        test_df.to_csv(
            output_dir / "test.csv",
            index=False,
        )

        print(f"Train : {len(train_df)}")
        print(f"Validation : {len(val_df)}")
        print(f"Test : {len(test_df)}")