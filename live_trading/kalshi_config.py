from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv


def _read_pem_from_env_or_file() -> str:
    """
    Supports these env patterns:
    1) KALSHI_PRIVATE_KEY contains PEM text directly
    2) KALSHI_PRIVATE_KEY_FILE points to a PEM file
    3) KALSHI_PRIVATE_KEY_PATH points to a PEM file
    """
    key_inline = (os.getenv("KALSHI_PRIVATE_KEY") or "").strip()
    if key_inline.startswith("-----BEGIN") and "PRIVATE KEY" in key_inline:
        return key_inline

    key_file = os.getenv("KALSHI_PRIVATE_KEY_FILE") or os.getenv("KALSHI_PRIVATE_KEY_PATH") or ""
    key_file = key_file.strip()
    if not key_file:
        raise ValueError("Missing private key. Set KALSHI_PRIVATE_KEY or KALSHI_PRIVATE_KEY_FILE or KALSHI_PRIVATE_KEY_PATH in .env")

    pem_path = Path(key_file).expanduser()
    if not pem_path.exists():
        raise ValueError(f"Private key file not found at: {pem_path}")

    pem = pem_path.read_text(encoding="utf-8").strip()
    if not pem.startswith("-----BEGIN") or "PRIVATE KEY" not in pem:
        raise ValueError("Private key file exists but does not look like a PEM private key")

    return pem


def load_kalshi_config():
    """
    Returns the VENDOR KalshiConfig object from vendor/kalshi-deep-trading-bot/config.py
    """
    load_dotenv()

    api_key = (os.getenv("KALSHI_API_KEY") or "").strip()
    if not api_key:
        raise ValueError("Missing KALSHI_API_KEY in .env")

    use_demo = (os.getenv("KALSHI_USE_DEMO") or "true").strip().lower() == "true"
    private_key_pem = _read_pem_from_env_or_file()

    # Import vendor config dynamically from vendor folder (kalshi_demo_client adds it to sys.path)
    from config import KalshiConfig as VendorKalshiConfig  # type: ignore

    return VendorKalshiConfig(api_key=api_key, private_key=private_key_pem, use_demo=use_demo)
