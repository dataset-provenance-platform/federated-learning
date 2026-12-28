"""Encrypts what one service sends to another, so that only the receiver can read it.

Every training service makes a key pair when it starts and shows the public part. A sender uses
the public part to lock a message; only the private part, which never leaves the memory of the
service, opens it. (X25519 key agreement, HKDF-SHA256 and AES-256-GCM.)

This file is the same in both repositories, `api` and `federated-learning`. A test compares the
two copies.
"""

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.hashes import SHA256
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

KEY_PATTERN = r"^[0-9a-f]{64}$"
_KEY_BYTES = 32
# Every message has a key of its own, so one fixed nonce is never used twice with a key.
_NONCE = bytes(12)


class CannotOpen(Exception):
    """The message was locked for another key or another purpose, or it was changed."""


class ServiceKey:
    def __init__(self, private_key: bytes | None = None) -> None:
        """A new key, or one that the service keeps for longer than one run."""
        self._private = (
            X25519PrivateKey.from_private_bytes(private_key)
            if private_key
            else X25519PrivateKey.generate()
        )

    @property
    def public(self) -> str:
        return self._private.public_key().public_bytes_raw().hex()

    def open(self, sealed: bytes, purpose: str) -> bytes:
        try:
            sender = X25519PublicKey.from_public_bytes(sealed[:_KEY_BYTES])
            shared = self._private.exchange(sender)
            key = _message_key(shared, sealed[:_KEY_BYTES], bytes.fromhex(self.public))
            return AESGCM(key).decrypt(_NONCE, sealed[_KEY_BYTES:], purpose.encode())
        except (InvalidTag, ValueError) as error:
            raise CannotOpen from error


def seal(public_key: str, content: bytes, purpose: str) -> bytes:
    """Lock the content for the owner of the public key. The purpose must be named to open it."""
    receiver = bytes.fromhex(public_key)
    sender = X25519PrivateKey.generate()
    shared = sender.exchange(X25519PublicKey.from_public_bytes(receiver))
    mine = sender.public_key().public_bytes_raw()
    key = _message_key(shared, mine, receiver)
    return mine + AESGCM(key).encrypt(_NONCE, content, purpose.encode())


def _message_key(shared: bytes, sender: bytes, receiver: bytes) -> bytes:
    info = b"provenance-platform model v1" + sender + receiver
    return HKDF(algorithm=SHA256(), length=32, salt=None, info=info).derive(shared)
