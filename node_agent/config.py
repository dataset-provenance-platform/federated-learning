"""Settings of one node, read from the environment."""

from base64 import b64decode
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from common.http import UUID_PATTERN


class NodeSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    node_id: str = Field(pattern=UUID_PATTERN)
    node_api_key: SecretStr = Field(min_length=16)
    backend_public_key_file: Path

    # Encrypted datasets, and the key that only this node holds (32 bytes in Base64)
    dataset_dir: Path = Path("data/datasets")
    dataset_key: SecretStr
    # Decrypted copies exist only here, during a job. In Docker this is a memory folder.
    work_dir: Path = Path("var/work")
    result_dir: Path = Path("var/results")
    job_log_file: Path = Path("var/jobs.log")

    chain_rpc_url: str = "http://127.0.0.1:8545"
    contract_address: str = ""
    contract_address_file: Path | None = None
    # The second contract, which keeps the owners' decisions about researchers' own models
    model_contract_address: str = ""
    model_contract_address_file: Path | None = None

    # CA certificate of the aggregation server, for nodes on other computers (CI-4)
    flower_ca_file: Path | None = None

    training_threads: int = 2
    # A safeguard for when the backend cannot send its time-limit instruction
    max_job_minutes: int = 245

    def dataset_key_bytes(self) -> bytes:
        return b64decode(self.dataset_key.get_secret_value())
