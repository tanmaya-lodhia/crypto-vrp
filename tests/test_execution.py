"""Phase 3 execution: size caps, ticket construction, and the preflight gate."""

import pytest

from crypto_vrp import execution as ex


def structure(max_loss_usd=600.0):
    return {
        "max_loss_usd": max_loss_usd,
        "legs": {
            "short_put": {"name": "BTC-X-50000-P", "strike": 50000.0},
            "short_call": {"name": "BTC-X-70000-C", "strike": 70000.0},
            "long_put": {"name": "BTC-X-40000-P", "strike": 40000.0},
            "long_call": {"name": "BTC-X-80000-C", "strike": 80000.0},
        },
    }


def quotes():
    return {
        "BTC-X-50000-P": {"bid": 0.020, "ask": 0.024},
        "BTC-X-70000-C": {"bid": 0.020, "ask": 0.024},
        "BTC-X-40000-P": {"bid": 0.008, "ask": 0.010},
        "BTC-X-80000-C": {"bid": 0.008, "ask": 0.010},
    }


class TestCap:
    def test_clamps_to_hard_max(self):
        assert ex.cap_contracts(5.0) == ex.HARD_MAX_CONTRACTS

    def test_floors_to_step_and_minimum(self):
        # any positive request below the minimum still returns the exchange min
        assert ex.cap_contracts(0.0) == ex.DERIBIT_MIN
        assert ex.cap_contracts(0.17) == pytest.approx(0.1)


class TestTickets:
    def test_directions_and_prices(self):
        t = ex.build_tickets(structure(), 0.1, quotes())
        by = {x["role"]: x for x in t}
        assert by["short_put"]["direction"] == "sell"
        assert by["short_put"]["limit_btc"] == 0.020      # sold at bid
        assert by["long_call"]["direction"] == "buy"
        assert by["long_call"]["limit_btc"] == 0.010       # bought at ask
        assert all(x["amount"] == 0.1 for x in t)

    def test_missing_quote_returns_none(self):
        q = quotes()
        del q["BTC-X-80000-C"]
        assert ex.build_tickets(structure(), 0.1, q) is None


class TestPreflight:
    def test_blocks_when_not_enter(self):
        ok, why = ex.preflight({"decision": "FLAT"}, 0.1, structure(), 800)
        assert not ok and "ENTER" in why

    def test_blocks_oversize(self):
        ok, why = ex.preflight({"decision": "ENTER"}, 1.0, structure(), 80_000)
        assert not ok and "micro cap" in why

    def test_blocks_when_max_loss_exceeds_cap(self):
        ok, why = ex.preflight({"decision": "ENTER"}, 0.1, structure(max_loss_usd=20_000), 800)
        assert not ok and "max loss" in why

    def test_passes_when_all_ok(self):
        ok, why = ex.preflight({"decision": "ENTER"}, 0.1, structure(600.0), 800)
        assert ok and why == "ok"
