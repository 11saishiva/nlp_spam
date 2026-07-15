from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd


class BaseLoader(ABC):
    """
    Abstract base class for all dataset loaders.
    """

    def __init__(self, csv_path: Path):
        self.csv_path = Path(csv_path)

    @abstractmethod
    def load(self) -> pd.DataFrame:
        """
        Returns standardized dataframe with columns:

        message
        label
        source
        category
        """
        pass