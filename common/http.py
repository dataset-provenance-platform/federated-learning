"""What the three services share: the key check and the error format."""

import secrets
from collections.abc import Callable
from typing import Annotated

from fastapi import FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict
from pydantic.alias_generators import to_camel

VERSION = "1.0.0"
UUID_PATTERN = r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"


class Message(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


class ServiceError(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


def key_check(header: str, expected: str) -> Callable[[str], None]:
    """A dependency that refuses calls without the service's secret key."""

    def check(key: Annotated[str, Header(alias=header)] = "") -> None:
        if not secrets.compare_digest(key.encode(), expected.encode()):
            raise ServiceError(403, "wrong_key", "The API key is not valid")

    return check


def use_error_format(app: FastAPI) -> None:
    @app.exception_handler(ServiceError)
    def service_error(_: Request, error: ServiceError) -> JSONResponse:
        return _body(error.status, error.code, error.message)

    @app.exception_handler(RequestValidationError)
    def validation_error(_: Request, error: RequestValidationError) -> JSONResponse:
        fields = [".".join(str(part) for part in item["loc"][1:]) for item in error.errors()]
        return _body(422, "invalid", f"Check these fields: {', '.join(fields)}", fields)


def _body(status: int, code: str, message: str, details: list[str] | None = None) -> JSONResponse:
    return JSONResponse(
        {"code": code, "message": message, "details": details or []}, status_code=status
    )
