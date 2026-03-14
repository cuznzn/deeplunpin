"""Market data providers: Binance, Bybit, Yahoo Finance."""

from .base import MarketProviderBase
from .binance import BinanceProvider
from .bybit import BybitProvider
from .yahoo import YahooProvider

PROVIDERS = {
    "binance": BinanceProvider,
    "bybit": BybitProvider,
    "yahoo": YahooProvider,
}


def get_provider(name: str) -> MarketProviderBase:
    if name not in PROVIDERS:
        raise ValueError(f"Unknown provider: {name}. Choose from {list(PROVIDERS.keys())}")
    return PROVIDERS[name]()
