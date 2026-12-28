"""The node's own questions to the smart contracts: is this approved? (FR-087)"""

import json
from pathlib import Path
from typing import Any, Protocol
from uuid import UUID

import requests
from web3 import HTTPProvider, Web3
from web3.exceptions import Web3Exception

from node_agent.config import NodeSettings


def _abi(name: str) -> list[dict[str, Any]]:
    return json.loads((Path(__file__).parent / f"{name}.abi.json").read_text())


REGISTRY, MODELS = _abi("provenance_registry"), _abi("model_approvals")


class ChainUnavailable(Exception):
    pass


class Approvals(Protocol):
    def is_approved(self, request_id: str) -> bool: ...
    def is_model_approved(self, request_id: str, reference: str) -> bool: ...


class ContractApprovals:
    def __init__(self, settings: NodeSettings) -> None:
        self._settings = settings
        self._web3 = Web3(HTTPProvider(settings.chain_rpc_url, request_kwargs={"timeout": 5}))

    def is_approved(self, request_id: str) -> bool:
        settings = self._settings
        address = _address(settings.contract_address, settings.contract_address_file)
        return self._ask(address, REGISTRY, "isApproved", _key(request_id))

    def is_model_approved(self, request_id: str, reference: str) -> bool:
        settings = self._settings
        address = _address(settings.model_contract_address, settings.model_contract_address_file)
        model = bytes.fromhex(reference)
        return self._ask(address, MODELS, "isModelApproved", _key(request_id), model)

    def _ask(self, address: str, abi: list[dict[str, Any]], name: str, *values: bytes) -> bool:
        contract = self._web3.eth.contract(address=address, abi=abi)
        try:
            return bool(contract.functions[name](*values).call())
        except (requests.RequestException, Web3Exception, OSError) as error:
            raise ChainUnavailable("The blockchain did not answer") from error


def _address(address: str, file: Path | None) -> str:
    """Read on every call, because a contract may be deployed after the node starts."""
    if not address and file and file.exists():
        address = file.read_text().strip()
    if not address:
        raise ChainUnavailable("The contract address is not known")
    return Web3.to_checksum_address(address)


def _key(request_id: str) -> bytes:
    """Request IDs are stored in 32 bytes, with zeros before the 16 bytes of the UUID."""
    return UUID(request_id).bytes.rjust(32, b"\0")
