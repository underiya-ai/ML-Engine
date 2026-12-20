"""
Tokens of connected compute accounts (Kaggle), encrypted with Windows DPAPI.

DPAPI ties the ciphertext to the Windows account that encrypted it: the API (which saves a
token) and the worker (which uses it) must run as the same service account. The app secret
key is mixed in as "entropy", so a copy of the database alone, or another process of the
same Windows user that does not know the key, cannot decrypt it either.

Never log a token: use `redact` on any text that might contain one.
"""

import ctypes
import hashlib
import re
import sys
from ctypes import wintypes

from app.core.config import get_settings

CRYPTPROTECT_UI_FORBIDDEN = 0x01
_PURPOSE = b"ml-engine/compute-connection/v1"

# Kaggle API tokens ("KGAT_..."), legacy 32-hex keys, and anything after "token" / "key" =
_SECRET_PATTERNS = [
    re.compile(r"KGAT_[A-Za-z0-9_\-]{8,}"),
    re.compile(r"\b[0-9a-f]{32}\b"),
    re.compile(r"(?i)((?:api[_-]?)?(?:token|key)\s*[=:]\s*)\S+"),
]


class SecretError(Exception):
    """The token cannot be encrypted or decrypted (other Windows account, changed app key)."""


class _Blob(ctypes.Structure):
    _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]


def _blob(data: bytes) -> tuple[_Blob, ctypes.Array]:
    buffer = ctypes.create_string_buffer(data, len(data))
    return _Blob(len(data), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_char))), buffer


def _entropy() -> bytes:
    key = get_settings().secret_key.get_secret_value().encode()
    return hashlib.sha256(_PURPOSE + key).digest()


def _crypt32():
    if sys.platform != "win32":
        raise SecretError("Connected accounts need Windows (DPAPI)")
    return ctypes.windll.crypt32, ctypes.windll.kernel32


def protect(secret: str) -> bytes:
    crypt32, kernel32 = _crypt32()
    data_in, keep_in = _blob(secret.encode("utf-8"))
    entropy, keep_entropy = _blob(_entropy())
    data_out = _Blob()
    if not crypt32.CryptProtectData(ctypes.byref(data_in), None, ctypes.byref(entropy), None, None,
                                    CRYPTPROTECT_UI_FORBIDDEN, ctypes.byref(data_out)):
        raise SecretError("Windows could not encrypt the token")
    try:
        return ctypes.string_at(data_out.pbData, data_out.cbData)
    finally:
        kernel32.LocalFree(data_out.pbData)
        del keep_in, keep_entropy


def unprotect(blob: bytes) -> str:
    crypt32, kernel32 = _crypt32()
    data_in, keep_in = _blob(blob)
    entropy, keep_entropy = _blob(_entropy())
    data_out = _Blob()
    if not crypt32.CryptUnprotectData(ctypes.byref(data_in), None, ctypes.byref(entropy), None, None,
                                      CRYPTPROTECT_UI_FORBIDDEN, ctypes.byref(data_out)):
        raise SecretError("The saved token cannot be read here (another Windows account or a changed app "
                          "key). Please connect the account again.")
    try:
        return ctypes.string_at(data_out.pbData, data_out.cbData).decode("utf-8")
    finally:
        kernel32.LocalFree(data_out.pbData)
        del keep_in, keep_entropy


def redact(text: str | None, *secrets: str) -> str:
    """Remove the given secrets and anything that looks like a token from text shown or logged."""
    out = text or ""
    for secret in secrets:
        if secret and len(secret) >= 6:
            out = out.replace(secret, "[hidden]")
    for pattern in _SECRET_PATTERNS:
        out = pattern.sub(lambda m: (m.group(1) if m.lastindex else "") + "[hidden]", out)
    return out
