
from types import SimpleNamespace

import pandas as pd
import pytest

from python.prediction.unified_fixture_prediction_engine import (
    UnifiedFixturePredictionEngine,
    UnifiedFixturePredictionError,
)


def make_matches():
    return pd.DataFrame(
        [
            {
                "date": f"2026-01-{day:02d}",
                "home_team": "Arsenal",
                "away_team": "Chelsea",
                "home_goals": 2,
                "away_goals": 1,
            }
            for day in range(1, 11)
        ]
        + [
            {
                "date": f"2026-02-{day:02d}",
                "home_team": "Liverpool",
                "away_team": "Chelsea",
                "home_goals": 1,
                "away_goals": 1,
            }
            for day in range(1, 6)
        ]
        + [
            {
                "date": "2026-12-20",
                "home_team": "Arsenal",
                "away_team": "Chelsea",
                "home_goals": 4,
                "away_goals": 0,
            }
        ]
    )


class FakeFixtureAnalysisEngine:
    def __init__(self):
        self.received_matches = None
        self.received_fixture_date = None

    def analyze(
        self,
        matches,
        home_team,
        away_team,
        fixture_date=None,
        news=None,
    ):
        self.received_matches = matches.copy()
        self.received_fixture_date = fixture_date

        return SimpleNamespace(
            warnings=[],
            point_in_time_validated=True,
            sufficient_data=True,
        )


class FakePredictionEngine:
    def __init__(self, home_probability=0.55):
        self.home_probability = home_probability
        self.received_matches = None
        self.received_as_of_date = None

    def analyze(
        self,
        matches,
        home_team,
        away_team,
        as_of_date=None,
    ):
        self.received_matches = matches.copy()
        self.received_as_of_date = as_of_date

        return SimpleNamespace(
            home_win_probability=self.home_probability,
            draw_probability=0.25,
            away_win_probability=1.0 - self.home_probability - 0.25,
            over_under_probabilities={
                "over_1_5": 0.80,
                "under_1_5": 0.20,
                "over_2_5": 0.55,
                "under_2_5": 0.45,
                "over_3_5": 0.30,
                "under_3_5": 0.70,
            },
            btts_probabilities={
                "yes": 0.60,
                "no": 0.40,
            },
            scoreline_probabilities={
                "0-0": 0.10,
                "1-0": 0.15,
                "0-1": 0.10,
                "1-1": 0.20,
                "2-0": 0.15,
                "0-2": 0.10,
                "2-1": 0.10,
                "1-2": 0.10,
            },
            home_expected_goals=1.65,
            away_expected_goals=1.05,
            expected_total_goals=2.70,
            data_quality={"matches_used": 10},
        )


class FakeCalibrator:
    def __init__(self):
        self.binary_calls = []
        self.multiclass_calls = []

    def calibrate_binary(self, market, probabilities):
        self.binary_calls.append((market, probabilities.copy()))
        return probabilities + 0.05

    def calibrate_multiclass(self, market, probabilities):
        self.multiclass_calls.append((market, probabilities.copy()))
        return probabilities.copy()


def build_engine(
    selection=None,
    calibrators=None,
):
    analysis = FakeFixtureAnalysisEngine()
    poisson = FakePredictionEngine(0.55)
    dixon = FakePredictionEngine(0.50)

    engine = UnifiedFixturePredictionEngine(
        fixture_analysis_engine=analysis,
        poisson_engine=poisson,
        dixon_coles_engine=dixon,
        calibrators_by_model=calibrators,
        model_selection_result=selection,
    )

    return engine, analysis, poisson, dixon


def test_requires_valid_fixture_date():
    engine, _, _, _ = build_engine()

    with pytest.raises(UnifiedFixturePredictionError):
        engine.analyze(
            make_matches(),
            "Arsenal",
            "Chelsea",
            fixture_date="not-a-date",
        )


def test_requires_different_non_empty_teams():
    engine, _, _, _ = build_engine()

    with pytest.raises(UnifiedFixturePredictionError):
        engine.analyze(
            make_matches(),
            "Arsenal",
            "Arsenal",
            fixture_date="2026-12-25",
        )

    with pytest.raises(UnifiedFixturePredictionError):
        engine.analyze(
            make_matches(),
            "",
            "Chelsea",
            fixture_date="2026-12-25",
        )


def test_accepts_lowercase_historical_schema():
    engine, _, poisson, _ = build_engine()

    result = engine.analyze(
        make_matches(),
        "Arsenal",
        "Chelsea",
        fixture_date="2026-12-25",
    )

    assert result.status == "MODEL_PREDICTIONS_AVAILABLE_NO_SELECTION"
    assert "Poisson" in result.model_predictions
    assert poisson.received_matches is not None
    assert "Date" in poisson.received_matches.columns
    assert "HomeTeam" in poisson.received_matches.columns


def test_accepts_uppercase_historical_schema():
    matches = make_matches()
    matches.columns = [
        "Date",
        "HomeTeam",
        "AwayTeam",
        "FTHG",
        "FTAG",
    ]

    engine, _, _, _ = build_engine()

    result = engine.analyze(
        matches,
        "Arsenal",
        "Chelsea",
        fixture_date="2026-12-25",
    )

    assert len(result.model_predictions) == 2


def test_excludes_matches_on_or_after_fixture_date():
    engine, analysis, poisson, dixon = build_engine()

    engine.analyze(
        make_matches(),
        "Arsenal",
        "Chelsea",
        fixture_date="2026-12-20",
    )

    assert (
        analysis.received_matches["date"]
        < pd.Timestamp("2026-12-20", tz="UTC")
    ).all()

    assert (
        poisson.received_matches["Date"]
        < pd.Timestamp("2026-12-20", tz="UTC")
    ).all()

    assert (
        dixon.received_matches["Date"]
        < pd.Timestamp("2026-12-20", tz="UTC")
    ).all()


def test_does_not_mutate_caller_dataframe():
    matches = make_matches()
    original = matches.copy(deep=True)

    engine, _, _, _ = build_engine()

    engine.analyze(
        matches,
        "Arsenal",
        "Chelsea",
        fixture_date="2026-12-25",
    )

    pd.testing.assert_frame_equal(matches, original)


def test_returns_both_model_predictions_and_expected_goals():
    engine, _, _, _ = build_engine()

    result = engine.analyze(
        make_matches(),
        "Arsenal",
        "Chelsea",
        fixture_date="2026-12-25",
    )

    assert set(result.model_predictions) == {
        "Poisson",
        "Dixon-Coles",
    }

    poisson = result.model_predictions["Poisson"]

    assert poisson.expected_goals == {
        "home": 1.65,
        "away": 1.05,
        "total": 2.70,
    }

    assert (
        poisson.raw_market_probabilities["1X2"]["home_win"]
        == pytest.approx(0.55)
    )
    assert (
        poisson.raw_market_probabilities["1X2"]["draw"]
        == pytest.approx(0.25)
    )
    assert (
        poisson.raw_market_probabilities["1X2"]["away_win"]
        == pytest.approx(0.20)
    )

    assert poisson.raw_market_probabilities["BTTS"] == {
        "yes": 0.60,
        "no": 0.40,
    }


def test_derived_markets_are_generated_for_both_models():
    engine, _, _, _ = build_engine()

    result = engine.analyze(
        make_matches(),
        "Arsenal",
        "Chelsea",
        fixture_date="2026-12-25",
    )

    for model_name in ("Poisson", "Dixon-Coles"):
        prediction = result.model_predictions[model_name]

        assert prediction.derived_markets is not None
        assert prediction.derived_markets.scoreline_count == 8
        assert prediction.derived_markets.probability_mass_covered == pytest.approx(
            1.0
        )

        assert prediction.derived_markets.double_chance["1X"] == pytest.approx(
            0.70
        )

        assert prediction.derived_markets.double_chance["X2"] == pytest.approx(
            0.60
        )

        assert prediction.derived_markets.total_goals["over_2_5"] == pytest.approx(
            0.20
        )


def test_derived_markets_are_calculated_independently_per_model():
    engine, _, poisson_engine, dixon_engine = build_engine()

    result = engine.analyze(
        make_matches(),
        "Arsenal",
        "Chelsea",
        fixture_date="2026-12-25",
    )

    poisson = result.model_predictions["Poisson"]
    dixon = result.model_predictions["Dixon-Coles"]

    assert poisson.derived_markets is not dixon.derived_markets

    assert poisson.raw_scoreline_probabilities == (
        poisson_engine.analyze(
            make_matches().assign(
                date=pd.to_datetime(make_matches()["date"], utc=True)
            ).rename(
                columns={
                    "date": "Date",
                    "home_team": "HomeTeam",
                    "away_team": "AwayTeam",
                    "home_goals": "FTHG",
                    "away_goals": "FTAG",
                }
            ),
            "Arsenal",
            "Chelsea",
            as_of_date=pd.Timestamp("2026-12-25", tz="UTC"),
        ).scoreline_probabilities
    )


def test_calibrates_each_model_using_its_own_calibrator():
    poisson_calibrator = FakeCalibrator()
    dixon_calibrator = FakeCalibrator()

    engine, _, _, _ = build_engine(
        calibrators={
            "Poisson": poisson_calibrator,
            "Dixon-Coles": dixon_calibrator,
        }
    )

    result = engine.analyze(
        make_matches(),
        "Arsenal",
        "Chelsea",
        fixture_date="2026-12-25",
    )

    poisson = result.model_predictions["Poisson"]
    dixon = result.model_predictions["Dixon-Coles"]

    assert poisson.calibrated_market_probabilities["BTTS"] == {
        "yes": pytest.approx(0.65),
        "no": pytest.approx(0.35),
    }

    assert dixon.calibrated_market_probabilities["BTTS"] == {
        "yes": pytest.approx(0.65),
        "no": pytest.approx(0.35),
    }

    assert len(poisson_calibrator.binary_calls) == 4
    assert len(dixon_calibrator.binary_calls) == 4


def test_calibration_uses_expected_market_names():
    calibrator = FakeCalibrator()

    engine, _, _, _ = build_engine(
        calibrators={"Poisson": calibrator}
    )

    engine.analyze(
        make_matches(),
        "Arsenal",
        "Chelsea",
        fixture_date="2026-12-25",
    )

    binary_market_names = {
        market for market, _ in calibrator.binary_calls
    }

    assert binary_market_names == {
        "btts",
        "over_1_5",
        "over_2_5",
        "over_3_5",
    }

    assert [
        market for market, _ in calibrator.multiclass_calls
    ] == ["1x2"]


def test_uses_historical_model_selection_result():
    selection = SimpleNamespace(
        selected_models={
            "1X2": "Poisson",
            "BTTS": "Dixon-Coles",
        }
    )

    engine, _, _, _ = build_engine(selection=selection)

    result = engine.analyze(
        make_matches(),
        "Arsenal",
        "Chelsea",
        fixture_date="2026-12-25",
    )

    assert result.selected_models == {
        "1X2": "Poisson",
        "BTTS": "Dixon-Coles",
    }

    assert (
        result.selected_market_probabilities["1X2"]["home_win"]
        == pytest.approx(0.55)
    )
    assert (
        result.selected_market_probabilities["BTTS"]["yes"]
        == pytest.approx(0.60)
    )
    assert result.status == "PREDICTIONS_AVAILABLE"


def test_selected_calibrated_probabilities_are_separate_from_raw():
    selection = SimpleNamespace(
        selected_models={"BTTS": "Poisson"}
    )
    calibrator = FakeCalibrator()

    engine, _, _, _ = build_engine(
        selection=selection,
        calibrators={"Poisson": calibrator},
    )

    result = engine.analyze(
        make_matches(),
        "Arsenal",
        "Chelsea",
        fixture_date="2026-12-25",
    )

    assert (
        result.selected_market_probabilities["BTTS"]["yes"]
        == pytest.approx(0.60)
    )

    assert (
        result.calibrated_selected_market_probabilities["BTTS"]["yes"]
        == pytest.approx(0.65)
    )

    assert (
        result.calibrated_selected_market_probabilities["BTTS"]["no"]
        == pytest.approx(0.35)
    )


def test_unfitted_calibrator_market_produces_warning_not_fake_calibration():
    class UnfittedCalibrator:
        def calibrate_binary(self, market, probabilities):
            from python.prediction.probability_calibration_engine import (
                ProbabilityCalibrationError,
            )
            raise ProbabilityCalibrationError(
                f"No fitted binary calibration model exists for '{market}'."
            )

        def calibrate_multiclass(self, market, probabilities):
            from python.prediction.probability_calibration_engine import (
                ProbabilityCalibrationError,
            )
            raise ProbabilityCalibrationError(
                f"No fitted multiclass calibration model exists for '{market}'."
            )

    engine, _, _, _ = build_engine(
        calibrators={"Poisson": UnfittedCalibrator()}
    )

    result = engine.analyze(
        make_matches(),
        "Arsenal",
        "Chelsea",
        fixture_date="2026-12-25",
    )

    poisson = result.model_predictions["Poisson"]

    assert poisson.raw_market_probabilities
    assert poisson.calibrated_market_probabilities == {}
    assert any(
        "was not calibrated" in warning
        for warning in poisson.warnings
    )


def test_no_model_selection_does_not_invent_preferred_model():
    engine, _, _, _ = build_engine()

    result = engine.analyze(
        make_matches(),
        "Arsenal",
        "Chelsea",
        fixture_date="2026-12-25",
    )

    assert result.selected_models == {}
    assert result.selected_market_probabilities == {}
    assert result.model_predictions
    assert any(
        "No historical model-selection result" in warning
        for warning in result.warnings
    )


def test_invalid_model_selection_is_reported():
    selection = SimpleNamespace(
        selected_models={"1X2": "UnknownModel"}
    )

    engine, _, _, _ = build_engine(selection=selection)

    result = engine.analyze(
        make_matches(),
        "Arsenal",
        "Chelsea",
        fixture_date="2026-12-25",
    )

    assert result.selected_models == {}
    assert any(
        "not available" in warning
        for warning in result.warnings
    )


def test_empty_history_produces_no_predictions():
    matches = make_matches().iloc[0:0].copy()

    engine, _, _, _ = build_engine()

    with pytest.raises(UnifiedFixturePredictionError):
        engine.analyze(
            matches,
            "Arsenal",
            "Chelsea",
            fixture_date="2026-12-25",
        )


def test_invalid_historical_rows_are_removed_and_reported():
    matches = make_matches()

    matches["home_goals"] = matches["home_goals"].astype(object)

    matches.loc[0, "date"] = "invalid-date"
    matches.loc[1, "home_goals"] = "invalid"

    engine, _, _, _ = build_engine()

    result = engine.analyze(
        matches,
        "Arsenal",
        "Chelsea",
        fixture_date="2026-12-25",
    )

    assert any(
        "invalid dates" in warning
        for warning in result.warnings
    )
    assert any(
        "invalid goal values" in warning
        for warning in result.warnings
    )


def test_summary_is_serialisable_dictionary():
    engine, _, _, _ = build_engine()

    result = engine.analyze(
        make_matches(),
        "Arsenal",
        "Chelsea",
        fixture_date="2026-12-25",
    )

    summary = result.summary()

    assert summary["home_team"] == "Arsenal"
    assert summary["away_team"] == "Chelsea"
    assert summary["status"] == "MODEL_PREDICTIONS_AVAILABLE_NO_SELECTION"
    assert "Poisson" in summary["model_predictions"]
    assert summary["model_predictions"]["Poisson"]["derived_markets"] is not None
