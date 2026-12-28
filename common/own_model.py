"""The part of an order that carries a researcher's own model."""

from base64 import b64decode
from typing import Any

from pydantic import Field

from common.http import Message, ServiceError
from common.sealing import KEY_PATTERN, CannotOpen, ServiceKey
from training.catalog import OWN_DESIGN
from training.package import BadPackage, Package, fingerprint, read

FINGERPRINT_PATTERN = r"^[0-9a-f]{64}$"


class OwnModel(Message):
    # The fingerprint that the owner approved
    reference: str = Field(pattern=FINGERPRINT_PATTERN)
    # The package in Base64, encrypted for the service that receives it
    package: str = Field(max_length=32_000_000)
    # The result is encrypted for this key of the platform before it is written anywhere.
    result_key: str = Field(pattern=KEY_PATTERN)

    def facts(self) -> dict[str, Any]:
        """What the job process and the files of a service may show: everything but the package."""
        return self.model_dump(by_alias=True, exclude={"package"})


def open_package(
    template_id: str, model: OwnModel | None, key: ServiceKey, purpose: str
) -> bytes | None:
    """The checked package of an own model, or None for an installed template."""
    if (template_id == OWN_DESIGN) != (model is not None):
        raise ServiceError(403, "model_refused", "The order and its template do not fit together")
    if model is None:
        return None
    try:
        package = key.open(b64decode(model.package), purpose)
    except (CannotOpen, ValueError) as error:
        # The service restarted after it showed its key. The backend asks again.
        raise ServiceError(503, "key_changed", "The model was encrypted for another key") from error
    if fingerprint(package) != model.reference:
        raise ServiceError(403, "model_refused", "The model is not the one that was approved")
    try:
        read(package)
    except BadPackage as error:
        raise ServiceError(403, "model_refused", str(error)) from error
    return package


def package_of(private: dict[str, bytes]) -> Package | None:
    """The model that a job process received from its service."""
    return read(private["package"]) if "package" in private else None
