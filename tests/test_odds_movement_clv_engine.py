
from datetime import datetime, timezone, timedelta

import pytest

from python.prediction.odds_movement_clv_engine import (
    OddsMovementCLVEngine,
    OddsMovementCLVError,
)


@pytest.fixture
def engine():
    return OddsMovementCLVEngine()


def make_observation(
    timestamp,
    odds,
    observation_type="OBSERVED",
    bookmaker="BookmakerA",
):
    return {
        "timestamp": timestamp,
        "decimal_odds": odds,
        "bookmaker": bookmaker,
        "observation_type": observation_type,
    }


def make_selection(
    observations=None,
    fixture_id="FIXTURE001",
    market="1X2",
    outcome="HOME",
    bookmaker="BookmakerA",
):
    return {
        "fixture_id": fixture_id,
        "market": market,
        "outcome": outcome,
        "bookmaker": bookmaker,
        "observations": observations or [],
    }


def test_empty_input_returns_no_measurable_clv(engine):
    result = engine.analyze([])

    assert result.selection_count == 0
    assert result.measurable_clv_count == 0
    assert result.unavailable_clv_count == 0
    assert result.average_clv is None
    assert result.status == "NO_MEASURABLE_CLV"


def test_positive_clv_when_placed_odds_exceed_closing_odds(engine):
    now = datetime.now(timezone.utc)

    selection = make_selection([
        make_observation(
            now,
            2.20,
            "OPENING",
        ),
        make_observation(
            now + timedelta(hours=1),
            2.10,
            "PLACED",
        ),
        make_observation(
            now + timedelta(hours=2),
            1.90,
            "CLOSING",
        ),
    ])

    result = engine.analyze([selection])
    item = result.selections[0]

    assert item.opening_odds == 2.20
    assert item.placed_odds == 2.10
    assert item.closing_odds == 1.90
    assert item.clv == pytest.approx((2.10 / 1.90) - 1)
    assert item.status == "POSITIVE_CLV"
    assert item.movement_direction == "FAVOURED_SELECTION"


def test_negative_clv_when_placed_odds_below_closing_odds(engine):
    now = datetime.now(timezone.utc)

    selection = make_selection([
        make_observation(now, 2.00, "OPENING"),
        make_observation(
            now + timedelta(hours=1),
            1.80,
            "PLACED",
        ),
        make_observation(
            now + timedelta(hours=2),
            2.00,
            "CLOSING",
        ),
    ])

    item = engine.analyze([selection]).selections[0]

    assert item.clv == pytest.approx(-0.10)
    assert item.status == "NEGATIVE_CLV"
    assert item.movement_direction == "OPPOSED_SELECTION"


def test_break_even_clv(engine):
    now = datetime.now(timezone.utc)

    selection = make_selection([
        make_observation(
            now,
            2.00,
            "PLACED",
        ),
        make_observation(
            now + timedelta(hours=1),
            2.00,
            "CLOSING",
        ),
    ])

    item = engine.analyze([selection]).selections[0]

    assert item.clv == pytest.approx(0)
    assert item.status == "BREAK_EVEN_CLV"
    assert item.movement_direction == "NO_MATERIAL_MOVEMENT"


def test_missing_closing_odds_makes_clv_unavailable(engine):
    now = datetime.now(timezone.utc)

    selection = make_selection([
        make_observation(now, 2.00, "OPENING"),
        make_observation(
            now + timedelta(hours=1),
            1.90,
            "PLACED",
        ),
    ])

    item = engine.analyze([selection]).selections[0]

    assert item.clv is None
    assert item.status == "UNAVAILABLE"
    assert item.closing_odds is None
    assert any("Closing odds" in reason for reason in item.reasons)


def test_missing_placed_odds_makes_clv_unavailable(engine):
    now = datetime.now(timezone.utc)

    selection = make_selection([
        make_observation(now, 2.00, "OPENING"),
        make_observation(
            now + timedelta(hours=1),
            1.80,
            "CLOSING",
        ),
    ])

    item = engine.analyze([selection]).selections[0]

    assert item.clv is None
    assert item.status == "UNAVAILABLE"
    assert any("Placed odds" in reason for reason in item.reasons)


def test_opening_to_closing_movement_calculation(engine):
    now = datetime.now(timezone.utc)

    selection = make_selection([
        make_observation(now, 2.00, "OPENING"),
        make_observation(
            now + timedelta(hours=1),
            1.80,
            "CLOSING",
        ),
    ])

    item = engine.analyze([selection]).selections[0]

    assert item.absolute_movement == pytest.approx(-0.20)
    assert item.percentage_movement == pytest.approx(-10.0)


def test_observations_are_sorted_by_timestamp(engine):
    now = datetime.now(timezone.utc)

    selection = make_selection([
        make_observation(
            now + timedelta(hours=2),
            1.80,
            "CLOSING",
        ),
        make_observation(
            now,
            2.00,
            "OPENING",
        ),
        make_observation(
            now + timedelta(hours=1),
            1.90,
            "PLACED",
        ),
    ])

    item = engine.analyze([selection]).selections[0]

    assert item.opening_odds == 2.00
    assert item.placed_odds == 1.90
    assert item.closing_odds == 1.80


def test_first_explicit_placed_observation_is_used(engine):
    now = datetime.now(timezone.utc)

    selection = make_selection([
        make_observation(
            now,
            2.10,
            "PLACED",
        ),
        make_observation(
            now + timedelta(minutes=5),
            2.00,
            "PLACED",
        ),
        make_observation(
            now + timedelta(minutes=10),
            1.90,
            "CLOSING",
        ),
    ])

    item = engine.analyze([selection]).selections[0]

    assert item.placed_odds == 2.10


def test_last_explicit_closing_observation_is_used(engine):
    now = datetime.now(timezone.utc)

    selection = make_selection([
        make_observation(
            now,
            2.10,
            "PLACED",
        ),
        make_observation(
            now + timedelta(minutes=5),
            2.00,
            "CLOSING",
        ),
        make_observation(
            now + timedelta(minutes=10),
            1.90,
            "CLOSING",
        ),
    ])

    item = engine.analyze([selection]).selections[0]

    assert item.closing_odds == 1.90


def test_opening_odds_falls_back_to_first_observation(engine):
    now = datetime.now(timezone.utc)

    selection = make_selection([
        make_observation(now, 2.10),
        make_observation(
            now + timedelta(minutes=5),
            2.00,
            "PLACED",
        ),
        make_observation(
            now + timedelta(minutes=10),
            1.90,
            "CLOSING",
        ),
    ])

    item = engine.analyze([selection]).selections[0]

    assert item.opening_odds == 2.10


def test_multiple_selections_produce_market_summary(engine):
    now = datetime.now(timezone.utc)

    selections = [
        make_selection(
            [
                make_observation(now, 2.20, "PLACED"),
                make_observation(
                    now + timedelta(hours=1),
                    2.00,
                    "CLOSING",
                ),
            ],
            fixture_id="FIXTURE001",
            outcome="HOME",
        ),
        make_selection(
            [
                make_observation(now, 1.80, "PLACED"),
                make_observation(
                    now + timedelta(hours=1),
                    2.00,
                    "CLOSING",
                ),
            ],
            fixture_id="FIXTURE002",
            outcome="AWAY",
        ),
    ]

    result = engine.analyze(selections)
    market = result.market_summaries["1X2"]

    assert market.selection_count == 2
    assert market.measurable_clv_count == 2
    assert market.positive_clv_count == 1
    assert market.negative_clv_count == 1
    assert market.positive_clv_rate == pytest.approx(0.5)


def test_unavailable_clv_is_counted_separately(engine):
    now = datetime.now(timezone.utc)

    selections = [
        make_selection(
            [
                make_observation(now, 2.10, "PLACED"),
                make_observation(
                    now + timedelta(hours=1),
                    2.00,
                    "CLOSING",
                ),
            ],
            fixture_id="FIXTURE001",
        ),
        make_selection(
            [
                make_observation(now, 2.00, "PLACED"),
            ],
            fixture_id="FIXTURE002",
        ),
    ]

    result = engine.analyze(selections)

    assert result.selection_count == 2
    assert result.measurable_clv_count == 1
    assert result.unavailable_clv_count == 1
    assert len(result.warnings) == 1


def test_clv_percentage_is_reported(engine):
    now = datetime.now(timezone.utc)

    selection = make_selection([
        make_observation(
            now,
            2.10,
            "PLACED",
        ),
        make_observation(
            now + timedelta(hours=1),
            2.00,
            "CLOSING",
        ),
    ])

    item = engine.analyze([selection]).selections[0]

    assert item.clv_percentage == pytest.approx(5.0)


def test_same_fixture_different_markets_are_allowed(engine):
    now = datetime.now(timezone.utc)

    selections = [
        make_selection(
            [
                make_observation(now, 2.10, "PLACED"),
                make_observation(
                    now + timedelta(hours=1),
                    2.00,
                    "CLOSING",
                ),
            ],
            market="1X2",
        ),
        make_selection(
            [
                make_observation(now, 1.90, "PLACED"),
                make_observation(
                    now + timedelta(hours=1),
                    1.80,
                    "CLOSING",
                ),
            ],
            market="OVER_2_5",
        ),
    ]

    result = engine.analyze(selections)

    assert set(result.market_summaries) == {
        "1X2",
        "OVER_2_5",
    }


def test_duplicate_selection_is_rejected(engine):
    now = datetime.now(timezone.utc)

    selection = make_selection([
        make_observation(now, 2.10, "PLACED"),
        make_observation(
            now + timedelta(hours=1),
            2.00,
            "CLOSING",
        ),
    ])

    with pytest.raises(OddsMovementCLVError):
        engine.analyze([selection, selection])


def test_different_bookmaker_observation_is_rejected(engine):
    now = datetime.now(timezone.utc)

    selection = make_selection([
        make_observation(
            now,
            2.10,
            "PLACED",
            bookmaker="BookmakerA",
        ),
        make_observation(
            now + timedelta(hours=1),
            2.00,
            "CLOSING",
            bookmaker="BookmakerB",
        ),
    ])

    with pytest.raises(OddsMovementCLVError):
        engine.analyze([selection])


@pytest.mark.parametrize("odds", [1, 0, -1, float("nan"), float("inf")])
def test_invalid_observation_odds_are_rejected(engine, odds):
    now = datetime.now(timezone.utc)

    selection = make_selection([
        make_observation(now, odds, "PLACED"),
    ])

    with pytest.raises(OddsMovementCLVError):
        engine.analyze([selection])


def test_naive_timestamp_is_rejected(engine):
    selection = make_selection([
        make_observation(
            datetime(2026, 1, 1),
            2.00,
            "PLACED",
        ),
    ])

    with pytest.raises(OddsMovementCLVError):
        engine.analyze([selection])


def test_missing_selection_identity_is_rejected(engine):
    selection = {
        "market": "1X2",
        "outcome": "HOME",
        "bookmaker": "BookmakerA",
        "observations": [],
    }

    with pytest.raises(OddsMovementCLVError):
        engine.analyze([selection])


def test_invalid_observation_type_is_rejected(engine):
    now = datetime.now(timezone.utc)

    selection = make_selection([
        make_observation(
            now,
            2.00,
            "UNKNOWN",
        ),
    ])

    with pytest.raises(OddsMovementCLVError):
        engine.analyze([selection])


def test_observations_must_be_a_list(engine):
    selection = make_selection()
    selection["observations"] = "invalid"

    with pytest.raises(OddsMovementCLVError):
        engine.analyze([selection])


def test_non_list_selections_are_rejected(engine):
    with pytest.raises(OddsMovementCLVError):
        engine.analyze("invalid")


def test_invalid_tolerance_is_rejected():
    with pytest.raises(OddsMovementCLVError):
        OddsMovementCLVEngine(
            break_even_tolerance=-0.1
        )


def test_market_summary_with_no_measurable_clv(engine):
    now = datetime.now(timezone.utc)

    selection = make_selection([
        make_observation(
            now,
            2.00,
            "PLACED",
        ),
    ])

    result = engine.analyze([selection])
    market = result.market_summaries["1X2"]

    assert market.selection_count == 1
    assert market.measurable_clv_count == 0
    assert market.average_clv is None
    assert market.positive_clv_rate is None


def test_summary_averages_only_measurable_clv(engine):
    now = datetime.now(timezone.utc)

    selections = [
        make_selection(
            [
                make_observation(now, 2.20, "PLACED"),
                make_observation(
                    now + timedelta(hours=1),
                    2.00,
                    "CLOSING",
                ),
            ],
            fixture_id="FIXTURE001",
        ),
        make_selection(
            [
                make_observation(now, 1.80, "PLACED"),
                make_observation(
                    now + timedelta(hours=1),
                    2.00,
                    "CLOSING",
                ),
            ],
            fixture_id="FIXTURE002",
        ),
        make_selection(
            [
                make_observation(now, 2.00, "PLACED"),
            ],
            fixture_id="FIXTURE003",
        ),
    ]

    result = engine.analyze(selections)

    assert result.measurable_clv_count == 2
    assert result.unavailable_clv_count == 1
    assert result.average_clv == pytest.approx(
        ((2.20 / 2.00 - 1) + (1.80 / 2.00 - 1)) / 2
    )
