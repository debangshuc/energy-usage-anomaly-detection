"""Configuration loading: YAML config plus environment-based secrets.

Secrets are read from the environment (populated from .env via python-dotenv)
and never stored or logged.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class TelegramCredentials:
    bot_token: str | None
    chat_id: str | None

    @property
    def configured(self) -> bool:
        return bool(self.bot_token and self.chat_id)


def load_config(path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Load config.yaml. Relative paths resolve against the repo root."""
    cfg_path = Path(path) if path else REPO_ROOT / "config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    return cfg


def resolve_path(relative_path: str | os.PathLike[str]) -> Path:
    """Resolve a config path against the repository root."""
    p = Path(relative_path)
    return p if p.is_absolute() else REPO_ROOT / p


def load_telegram_credentials() -> TelegramCredentials:
    """Read Telegram credentials from the environment (loading .env if present)."""
    load_dotenv(REPO_ROOT / ".env")
    return TelegramCredentials(
        bot_token=os.environ.get("TELEGRAM_BOT_TOKEN") or None,
        chat_id=os.environ.get("TELEGRAM_CHAT_ID") or None,
    )
