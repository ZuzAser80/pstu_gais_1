#!/usr/bin/env python3
"""Runtime initialization for the PSTU Socio Doc AI application."""

import sys


MINIMUM_PYTHON_VERSION = (3, 14)


def _configure_utf8(stream: object | None) -> None:
    """Configure a standard text stream to use UTF-8."""

    if stream is None:
        return

    encoding = getattr(stream, "encoding", None)
    reconfigure = getattr(stream, "reconfigure", None)

    if not isinstance(encoding, str):
        return

    if not callable(reconfigure):
        return

    if encoding.casefold() != "utf-8":
        reconfigure(encoding="utf-8")


def configure_runtime() -> None:
    """Validate Python version and configure standard streams."""

    if sys.version_info < MINIMUM_PYTHON_VERSION:
        required_version = ".".join(
            str(part) for part in MINIMUM_PYTHON_VERSION
        )

        current_version = sys.version.split()[0]

        raise RuntimeError(
            f"Python {required_version} or newer is required. "
            f"Current version: {current_version}"
        )

    _configure_utf8(sys.stdin)
    _configure_utf8(sys.stdout)


configure_runtime()
