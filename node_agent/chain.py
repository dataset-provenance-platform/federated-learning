"""The node's own question to the smart contract: is this request approved? (FR-087)"""

import json
from pathlib import Path
from typing import Protocol
from uuid import UUID

import requests
from web3 import HTTPProvider, Web3
from web3.exceptions import Web3Exception

from node_agent.config import NodeSettings

ABI = json.loads((Path(__file__).parent / "provenance_registry.abi.json").read_text())


class ChainUnavailable(Exception):
    pass


class Approvals(Protocol):
    def is_approved(self, request_id: str) -> bool: ...


class ContractApprovals:
    def __init__(self, settings: NodeSettings) -> None:
        self._settings = settings
        self._web3 = Web3(HTTPProvider(settings.chain_rpc_url, request_kwargs={"timeout": 5}))

    def _address(self) -> str:
        """Read on every call, because the contract may be deployed after the node starts."""
        address, file = self._settings.contract_address, self._settings.contract_address_file
        if not address and file and file.exists():
            address = file.read_text().strip()
        if not address:
            raise ChainUnavailable("The contract address is not known")
        return Web3.to_checksum_address(address)

    def is_approved(self, request_id: str) -> bool:
        contract = self._web3.eth.contract(address=self._address(), abi=ABI)
        # Request IDs are stored in 32 bytes, with zeros before the 16 bytes of the UUID.
        key = UUID(request_id).bytes.rjust(32, b"\0")
        try:
            return bool(contract.functions.isApproved(key).call())
        except (requests.RequestException, Web3Exception, OSError) as error:
            raise ChainUnavailable("The blockchain did not answer") from error
