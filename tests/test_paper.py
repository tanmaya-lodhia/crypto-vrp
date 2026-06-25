"""Phase 2 paper engine: exact inverse-settlement P&L and position lifecycle."""

import pytest

from crypto_vrp import paper


def make_legs(credit_shorts=0.05, cost_wings=0.02):
    """A symmetric condor around spot 100: shorts 90/110, wings 80/120."""
    return [
        {"name": "P90", "cp": "P", "strike": 90.0, "side": "short", "fill_btc": credit_shorts / 2},
        {"name": "C110", "cp": "C", "strike": 110.0, "side": "short", "fill_btc": credit_shorts / 2},
        {"name": "P80", "cp": "P", "strike": 80.0, "side": "long", "fill_btc": cost_wings / 2},
        {"name": "C120", "cp": "C", "strike": 120.0, "side": "long", "fill_btc": cost_wings / 2},
    ]


class TestInversePayoff:
    def test_call_itm(self):
        # max(0, 120-100)/120 = 20/120 BTC
        assert paper.inverse_payoff("C", 100.0, 120.0) == pytest.approx(20 / 120)

    def test_put_itm(self):
        assert paper.inverse_payoff("P", 100.0, 80.0) == pytest.approx(20 / 80)

    def test_otm_is_zero(self):
        assert paper.inverse_payoff("C", 100.0, 90.0) == 0.0
        assert paper.inverse_payoff("P", 100.0, 110.0) == 0.0


class TestCredit:
    def test_net_credit(self):
        legs = make_legs(0.05, 0.02)
        assert paper.condor_credit(legs) == pytest.approx(0.03)  # 0.05 in - 0.02 out


class TestSettlement:
    def test_expires_between_shorts_keeps_credit(self):
        legs = make_legs()
        # settle at 100: all legs OTM -> realised P&L == net credit
        assert paper.settle_pnl(legs, 100.0) == pytest.approx(paper.condor_credit(legs))

    def test_deep_crash_is_capped_at_defined_loss(self):
        legs = make_legs()
        credit = paper.condor_credit(legs)
        settle = 50.0  # far below the long put
        # short put owes (90-50)/50, long put receives (80-50)/50; net wing loss
        expected = credit + ((80 - 50) / 50 - (90 - 50) / 50)
        assert paper.settle_pnl(legs, settle) == pytest.approx(expected)

    def test_loss_never_exceeds_wing_width(self):
        legs = make_legs()
        credit = paper.condor_credit(legs)
        for settle in (1.0, 30.0, 60.0, 85.0, 150.0, 500.0):
            pnl = paper.settle_pnl(legs, settle)
            # widest wing is 10 USD; in BTC that is bounded by 10/settle
            assert pnl >= credit - 10.0 / settle - 1e-9


class TestMarkToMarket:
    def test_zero_spread_at_fills_is_flat(self):
        legs = make_legs()
        quotes = {leg["name"]: {"bid": leg["fill_btc"], "ask": leg["fill_btc"]} for leg in legs}
        assert paper.mark_to_market(legs, quotes) == pytest.approx(0.0)

    def test_missing_quote_returns_none(self):
        legs = make_legs()
        assert paper.mark_to_market(legs, {}) is None


class TestBuildLegs:
    def test_crosses_the_spread(self):
        structure = {"legs": {
            "short_put": {"name": "P90", "strike": 90.0},
            "short_call": {"name": "C110", "strike": 110.0},
            "long_put": {"name": "P80", "strike": 80.0},
            "long_call": {"name": "C120", "strike": 120.0},
        }}
        quotes = {
            "P90": {"bid": 0.020, "ask": 0.025}, "C110": {"bid": 0.020, "ask": 0.025},
            "P80": {"bid": 0.008, "ask": 0.010}, "C120": {"bid": 0.008, "ask": 0.010},
        }
        legs = paper.build_legs(structure, quotes)
        by = {leg["name"]: leg for leg in legs}
        assert by["P90"]["fill_btc"] == 0.020   # short sold at bid
        assert by["P80"]["fill_btc"] == 0.010    # long bought at ask
        # credit = shorts at bid - wings at ask = 0.04 - 0.02 = 0.02
        assert paper.condor_credit(legs) == pytest.approx(0.02)

    def test_missing_quote_aborts(self):
        structure = {"legs": {
            "short_put": {"name": "P90", "strike": 90.0},
            "short_call": {"name": "C110", "strike": 110.0},
            "long_put": {"name": "P80", "strike": 80.0},
            "long_call": {"name": "C120", "strike": 120.0},
        }}
        assert paper.build_legs(structure, {"P90": {"bid": 0.02}}) is None
