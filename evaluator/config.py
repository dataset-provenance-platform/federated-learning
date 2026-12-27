"""Settings of the evaluation environment, read from the environment."""

from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

FL_MODEL_FILE = "federated.npz"


class EvaluatorSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    evaluator_key: SecretStr = Field(min_length=16)
    # Holds train.csv, test.csv and dataset.json: a copy of the public or synthetic data
    evaluation_data_dir: Path = Path("data/evaluation")
    evaluation_result_dir: Path = Path("var/evaluations")
    training_threads: int = 2
    max_job_minutes: int = 245
