"""Deterministic arithmetic helpers used to verify worker toolchains."""

from dataclasses import dataclass


@dataclass(frozen=True)
class RateQuote:
    """Represents a unit rate calculation with optional fee."""

    subtotal: float
    fee: float
    total: float


def calculate_quote(units: int, unit_price: float, fee_rate: float = 0.05) -> RateQuote:
    """Compute subtotal, fee, and total rounded to 2 decimal places."""
    if units < 0:
        raise ValueError("units must be non-negative")
    if unit_price < 0:
        raise ValueError("unit_price must be non-negative")
    if not 0.0 <= fee_rate <= 1.0:
        raise ValueError("fee_rate must be between 0.0 and 1.0")

    subtotal = round(units * unit_price, 2)
    fee = round(subtotal * fee_rate, 2)
    total = round(subtotal + fee, 2)
    return RateQuote(subtotal=subtotal, fee=fee, total=total)
