from dataclasses import dataclass
from pathlib import Path

import yaml

from .constants import CONFIG_FILE


@dataclass(slots=True)
class ProjectConfig:
    name: str
    seed: int


@dataclass(slots=True)
class PathsConfig:
    raw_data: Path
    interim_data: Path
    processed_data: Path
    final_data: Path
    models: Path
    outputs: Path


@dataclass(slots=True)
class ModelConfig:
    architecture: str
    max_length: int


@dataclass(slots=True)
class TrainingConfig:
    train_split: float
    validation_split: float
    test_split: float

    batch_size: int
    learning_rate: float
    epochs: int

    weight_decay: float
    warmup_ratio: float

    early_stopping_patience: int


@dataclass(slots=True)
class PreprocessingConfig:
    lowercase: bool
    normalize_unicode: bool
    normalize_whitespace: bool
    replace_urls: bool
    replace_emails: bool
    replace_phone_numbers: bool
    remove_duplicates: bool
    remove_empty: bool


@dataclass(slots=True)
class LoggingConfig:
    level: str


@dataclass(slots=True)
class Config:
    project: ProjectConfig
    paths: PathsConfig
    model: ModelConfig
    training: TrainingConfig
    preprocessing: PreprocessingConfig
    logging: LoggingConfig


def load_config(path: Path = CONFIG_FILE) -> Config:

    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    project = ProjectConfig(**cfg["project"])

    paths = PathsConfig(
        raw_data=Path(cfg["paths"]["raw_data"]),
        interim_data=Path(cfg["paths"]["interim_data"]),
        processed_data=Path(cfg["paths"]["processed_data"]),
        final_data=Path(cfg["paths"]["final_data"]),
        models=Path(cfg["paths"]["models"]),
        outputs=Path(cfg["paths"]["outputs"]),
    )

    model = ModelConfig(**cfg["model"])

    training = TrainingConfig(**cfg["training"])

    preprocessing = PreprocessingConfig(**cfg["preprocessing"])

    logging = LoggingConfig(**cfg["logging"])

    return Config(
        project=project,
        paths=paths,
        model=model,
        training=training,
        preprocessing=preprocessing,
        logging=logging,
    )


config = load_config()