"""Phase 1 signal engine: regime filter, condor selection, sizing, decision."""

import math

import pytest

from crypto_vrp import signal as sig


def synthetic_surface(spot=60000.0, dvol=60.0, expiry_ms=1_800_000_000_000):
    """Symmetric OTM-decaying marks so a short condor earns a positive credit."""
    move = sig.horizon_move(spot, dvol)
    opts = []
    for k in range(40000, 82001, 2000):
        mark = 0.06 * math.exp(-0.5 * ((k - spot) / move) ** 2) + 0.002
        opts.append({"expiry_ms": expiry_ms, "strike": float(k), "cp": "P", "mark": mark})
        opts.append({"expiry_ms": expiry_ms, "strike": float(k), "cp": "C", "mark": mark})
    return opts


class TestRegime:
    def test_elevated_when_current_high(self):
        hist = list(range(40, 60)) + [80]   # latest is a clear high
        r = sig.regime_state(hist, lookback=504)
        assert r["elevated"] is True
        assert r["percentile"] > 0.9

    def test_not_elevated_when_current_low(self):
        hist = list(range(40, 80)) + [41]   # latest near the bottom
        r = sig.regime_state(hist)
        assert r["elevated"] is False


class TestHorizonMove:
    def test_one_sigma_move(self):
        # 60000 * 0.60 * sqrt(30/365)
        assert sig.horizon_move(60000, 60) == pytest.approx(60000 * 0.6 * math.sqrt(30 / 365))


class TestCondor:
    def test_strike_ordering_and_positive_credit(self):
        ic = sig.select_iron_condor(60000.0, 60.0, synthetic_surface())
        assert ic is not None
        assert ic["long_put"] < ic["short_put"] < 60000 < ic["short_call"] < ic["long_call"]
        assert ic["credit_usd"] > 0
        assert ic["max_loss_usd"] > 0
        # defined risk: max loss is bounded by the wider wing minus the credit
        width = max(ic["short_put"] - ic["long_put"], ic["long_call"] - ic["short_call"])
        assert ic["max_loss_usd"] == pytest.approx(width - ic["credit_usd"])

    def test_none_when_surface_too_sparse(self):
        thin = [{"expiry_ms": 1, "strike": 60000.0, "cp": "C", "mark": 0.01}]
        assert sig.select_iron_condor(60000.0, 60.0, thin) is None


class TestSizing:
    def test_respects_risk_budget(self):
        # $10k * 2% = $200 budget; $50 max loss -> 4 contracts
        assert sig.size_position(50.0, 10_000, 0.02) == 4

    def test_zero_when_too_expensive(self):
        assert sig.size_position(500.0, 10_000, 0.02) == 0


class TestBuildSignal:
    def test_flat_when_not_elevated(self):
        hist = list(range(40, 80)) + [41]
        s = sig.build_signal(hist, 60000.0, synthetic_surface(), trailing_rv=30)
        assert s["decision"] == "FLAT"
        assert "regime" in s["reason"]

    def test_flat_when_carry_negative(self):
        hist = list(range(40, 60)) + [80]          # elevated...
        s = sig.build_signal(hist, 60000.0, synthetic_surface(), trailing_rv=90)  # ...but RV>DVOL
        assert s["decision"] == "FLAT"
        assert "carry" in s["reason"]

    def test_enter_when_elevated_and_carry_positive(self):
        hist = list(range(40, 60)) + [80]
        # budget must clear the defined max loss per contract for a fill
        s = sig.build_signal(hist, 60000.0, synthetic_surface(dvol=80.0),
                             trailing_rv=40, capital_usd=500_000, risk_frac=0.05)
        assert s["decision"] == "ENTER"
        assert s["contracts"] >= 1
        assert s["structure"] is not None
