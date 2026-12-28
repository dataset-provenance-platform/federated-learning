"""Checks the job tokens that the backend signs (CI-3)."""

from dataclasses import dataclass
from typing import Any

import jwt

from common import clock

ISSUER = "dataset-provenance-platform"
LEEWAY_SECONDS = 5


class InvalidToken(Exception):
    pass


@dataclass(frozen=True)
class JobToken:
    node_id: str
    job_id: str
    request_id: str
    dataset_handle: str
    template_id: str
    hyperparameters: dict[str, Any]
    # Only for a researcher's own model: its fingerprint, and the key that encrypts the result
    model_ref: str | None = None
    result_key: str | None = None


def read_token(token: str, public_key: str) -> JobToken:
    """Return the claims of a genuine, unexpired token. The caller compares them."""
    try:
        claims = jwt.decode(
            token,
            public_key,
            algorithms=["EdDSA"],
            issuer=ISSUER,
            options={
                "require": ["aud", "iat", "exp"],
                # Checked below against the platform clock, and by the caller.
                "verify_exp": False,
                "verify_iat": False,
                "verify_aud": False,
            },
        )
        expired = clock.now() >= claims["exp"]
        early = claims["iat"] > clock.now() + LEEWAY_SECONDS
        if expired or early:
            raise InvalidToken("The job token has expired")
        return JobToken(
            node_id=claims["aud"],
            job_id=claims["jobId"],
            request_id=claims["requestId"],
            dataset_handle=claims["datasetHandle"],
            template_id=claims["templateId"],
            hyperparameters=claims["hyperparameters"],
            model_ref=claims.get("modelRef"),
            result_key=claims.get("resultKey"),
        )
    except (jwt.InvalidTokenError, KeyError, TypeError) as error:
        raise InvalidToken("The job token is not valid") from error
