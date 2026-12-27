"""Settings of the aggregation server, read from the environment."""

from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

BEGIN_FILE = "begin.json"


class AggregationSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    aggregation_key: SecretStr = Field(min_length=16)
    backend_public_key_file: Path
    # Where the nodes' Flower clients connect (CI-4)
    flower_address: str = "0.0.0.0:8080"
    # Certificates for nodes on other computers: CA, server certificate and its key
    flower_ca_file: Path | None = None
    flower_certificate_file: Path | None = None
    flower_key_file: Path | None = None

    result_dir: Path = Path("var/aggregation")
    join_timeout_seconds: int = 90
    training_threads: int = 1
    max_job_minutes: int = 245

    def certificate_files(self) -> list[str]:
        files = [self.flower_ca_file, self.flower_certificate_file, self.flower_key_file]
        return [str(file.resolve()) for file in files if file] if all(files) else []
