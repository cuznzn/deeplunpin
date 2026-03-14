"""Configuration loader: config.yaml and .env."""

import os
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

try:
    import yaml
    _HAS_YAML = True
except ImportError:
    _HAS_YAML = False

_PROJECT_ROOT = Path(__file__).resolve().parent

# Defaults
_config: dict[str, Any] = {
    "label_thresholds": {
        "strong_up": 0.01,
        "up": 0.0,
        "down": -0.01,
        "strong_down": -0.01,
    },
    "retrain_threshold": 200,
    "market_provider": "binance",
    "default_symbol": "BTCUSDT",
    "api_timeout": 10,
    "api_max_retries": 3,
    "shard_size": 0,  # 0 = no sharding
    "processing_version": "1.0",
}


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists() or not _HAS_YAML:
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}


def _deep_merge(base: dict, override: dict) -> dict:
    out = base.copy()
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load config from YAML and override with env vars."""
    path = config_path or _PROJECT_ROOT / "config.yaml"
    file_cfg = _load_yaml(path)
    cfg = _deep_merge(_config, file_cfg)

    # Env overrides
    if os.getenv("MARKET_PROVIDER"):
        cfg["market_provider"] = os.getenv("MARKET_PROVIDER")
    if os.getenv("DEFAULT_SYMBOL"):
        cfg["default_symbol"] = os.getenv("DEFAULT_SYMBOL")
    if os.getenv("API_TIMEOUT"):
        try:
            cfg["api_timeout"] = int(os.getenv("API_TIMEOUT"))
        except ValueError:
            pass
    if os.getenv("RETRAIN_THRESHOLD"):
        try:
            cfg["retrain_threshold"] = int(os.getenv("RETRAIN_THRESHOLD"))
        except ValueError:
            pass

    return cfg


def get_config() -> dict[str, Any]:
    """Get loaded config (lazy load)."""
    if not hasattr(get_config, "_cache"):
        get_config._cache = load_config()
    return get_config._cache


def get_project_root() -> Path:
    return _PROJECT_ROOT
