"""Unit tests for sample_repo.app.math_service."""

import pytest

from app.math_service import calculate_quote


def test_calculate_quote_standard() -> None:
    quote = calculate_quote(units=4, unit_price=25.0, fee_rate=0.1)
    assert quote.subtotal == 100.0
    assert quote.fee == 10.0
    assert quote.total == 110.0


def test_calculate_quote_rejects_negative_units() -> None:
    with pytest.raises(ValueError, match="units"):
        calculate_quote(units=-1, unit_price=10.0)
