"""macOS Keychain secret storage wrapper (keeps credentials out of disk/memory)."""

from __future__ import annotations

import subprocess
from typing import Protocol


class SecretBackend(Protocol):
    def get_secret(self, account: str) -> str | None: ...
    def set_secret(self, account: str, secret: str) -> None: ...
    def delete_secret(self, account: str) -> bool: ...


class InMemorySecretBackend:
    """Isolated secret store for tests and non-macOS CI environments."""

    def __init__(self) -> None:
        self._items: dict[str, str] = {}

    def get_secret(self, account: str) -> str | None:
        return self._items.get(account)

    def set_secret(self, account: str, secret: str) -> None:
        self._items[account] = secret

    def delete_secret(self, account: str) -> bool:
        return self._items.pop(account, None) is not None


class MacOSKeychainBackend:
    """Uses macOS `security` CLI to store credentials in the user's login Keychain."""

    def __init__(self, service: str = "com.wingman.secrets") -> None:
        self.service = service

    def get_secret(self, account: str) -> str | None:
        proc = subprocess.run(
            ["security", "find-generic-password", "-s", self.service, "-a", account, "-w"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            return None
        return proc.stdout.rstrip("\n")

    def set_secret(self, account: str, secret: str) -> None:
        proc = subprocess.run(
            [
                "security",
                "add-generic-password",
                "-U",
                "-s",
                self.service,
                "-a",
                account,
                "-w",
                secret,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Keychain write failed for {account!r}: {proc.stderr.strip()}")

    def delete_secret(self, account: str) -> bool:
        proc = subprocess.run(
            ["security", "delete-generic-password", "-s", self.service, "-a", account],
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.returncode == 0


class KeychainStore:
    """Facade for storing/retrieving secrets without exposing them to model-visible files."""

    def __init__(self, backend: SecretBackend | None = None) -> None:
        self._backend: SecretBackend = backend or MacOSKeychainBackend()

    def get(self, key: str) -> str | None:
        return self._backend.get_secret(key)

    def set(self, key: str, value: str) -> None:
        self._backend.set_secret(key, value)

    def delete(self, key: str) -> bool:
        return self._backend.delete_secret(key)
