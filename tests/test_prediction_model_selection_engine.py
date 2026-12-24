
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest

from python.prediction.prediction_model_selection_engine import (
    MarketModelSelection,
    ModelMarketPerformance,
    PredictionModelSelectionEngine,
    PredictionModelSelectionError,
    PredictionModelSelectionResult,
)


@dataclass
class FakeMetrics:
    sample_count: int = 30
    accuracy: float = 0.65
    brier_score: float = 0.20
    log_loss: float = 0.60
    expected_calibration_error: float = 0.05


@dataclass
class FakeBacktestResult:
    markets: dict = field(default_factory=dict)


@dataclass
class FakeWindow:
    model_results: dict = field(default_factory=dict)


@dataclass
class FakeWalkForwardResult:
    windows: list = field(default_factory=list)
    warnings: list = field(default_factory=list)


def make_result(
    poisson_metrics=None,
    dixon_metrics=None,
):
    model_results = {}

    if poisson_metrics is not None:
        model_results["Poisson"] = FakeBacktestResult(
            markets=poisson_metrics
        )

    if dixon_metrics is not None:
        model_results["Dixon-Coles"] = FakeBacktestResult(
            markets=dixon_metrics
        )

    return FakeWindow(model_results=model_results)


def make_walk_forward(windows):
    return FakeWalkForwardResult(windows=windows)


def test_engine_initializes_with_defaults():
    engine = PredictionModelSelectionEngine()

    assert engine.minimum_samples == 20
    assert engine.minimum_windows == 2


def test_engine_accepts_custom_configuration():
    engine = PredictionModelSelectionEngine(
        minimum_samples=50,
        minimum_windows=3,
    )

    assert engine.minimum_samples == 50
    assert engine.minimum_windows == 3


@pytest.mark.parametrize(
    "minimum_samples",
    [0, -1, 1.5, True, "20", None],
)
def test_invalid_minimum_samples_raises(minimum_samples):
    with pytest.raises(PredictionModelSelectionError):
        PredictionModelSelectionEngine(
            minimum_samples=minimum_samples
        )


@pytest.mark.parametrize(
    "minimum_windows",
    [0, -1, 1.5, True, "2", None],
)
def test_invalid_minimum_windows_raises(minimum_windows):
    with pytest.raises(PredictionModelSelectionError):
        PredictionModelSelectionEngine(
            minimum_windows=minimum_windows
        )


def test_none_input_raises():
    engine = PredictionModelSelectionEngine()

    with pytest.raises(PredictionModelSelectionError):
        engine.evaluate(None)


def test_missing_windows_attribute_raises():
    engine = PredictionModelSelectionEngine()

    with pytest.raises(PredictionModelSelectionError):
        engine.evaluate(SimpleNamespace())


def test_non_list_windows_raises():
    engine = PredictionModelSelectionEngine()

    with pytest.raises(PredictionModelSelectionError):
        engine.evaluate(SimpleNamespace(windows={}))


def test_empty_windows_returns_empty_result():
    engine = PredictionModelSelectionEngine()

    result = engine.evaluate(make_walk_forward([]))

    assert isinstance(result, PredictionModelSelectionResult)
    assert result.selected_models == {}
    assert result.market_results == {}
    assert any("No walk-forward windows" in w for w in result.warnings)


def test_source_warnings_are_preserved():
    engine = PredictionModelSelectionEngine()

    source = FakeWalkForwardResult(
        windows=[],
        warnings=["Original warning"],
    )

    result = engine.evaluate(source)

    assert "Original warning" in result.warnings


def test_selects_model_with_lower_brier_score():
    engine = PredictionModelSelectionEngine()

    windows = [
        make_result(
            {"1X2": FakeMetrics(brier_score=0.25)},
            {"1X2": FakeMetrics(brier_score=0.18)},
        ),
        make_result(
            {"1X2": FakeMetrics(brier_score=0.24)},
            {"1X2": FakeMetrics(brier_score=0.17)},
        ),
    ]

    result = engine.evaluate(make_walk_forward(windows))

    assert result.selected_models["1X2"] == "Dixon-Coles"


def test_selection_is_per_market():
    engine = PredictionModelSelectionEngine()

    windows = [
        make_result(
            {
                "1X2": FakeMetrics(brier_score=0.15),
                "BTTS": FakeMetrics(brier_score=0.25),
            },
            {
                "1X2": FakeMetrics(brier_score=0.20),
                "BTTS": FakeMetrics(brier_score=0.15),
            },
        ),
        make_result(
            {
                "1X2": FakeMetrics(brier_score=0.14),
                "BTTS": FakeMetrics(brier_score=0.24),
            },
            {
                "1X2": FakeMetrics(brier_score=0.19),
                "BTTS": FakeMetrics(brier_score=0.14),
            },
        ),
    ]

    result = engine.evaluate(make_walk_forward(windows))

    assert result.selected_models["1X2"] == "Poisson"
    assert result.selected_models["BTTS"] == "Dixon-Coles"


def test_requires_minimum_number_of_windows():
    engine = PredictionModelSelectionEngine(
        minimum_samples=1,
        minimum_windows=2,
    )

    windows = [
        make_result(
            {"1X2": FakeMetrics(sample_count=50)}
        )
    ]

    result = engine.evaluate(make_walk_forward(windows))

    assert "1X2" not in result.selected_models
    assert result.market_results["1X2"].selected_model is None
    assert any(
        "valid windows" in warning
        for warning in result.market_results["1X2"].warnings
    )


def test_requires_minimum_sample_count():
    engine = PredictionModelSelectionEngine(
        minimum_samples=100,
        minimum_windows=2,
    )

    windows = [
        make_result(
            {"1X2": FakeMetrics(sample_count=30)}
        ),
        make_result(
            {"1X2": FakeMetrics(sample_count=30)}
        ),
    ]

    result = engine.evaluate(make_walk_forward(windows))

    assert "1X2" not in result.selected_models
    assert any(
        "samples" in warning
        for warning in result.market_results["1X2"].warnings
    )


def test_aggregates_sample_counts():
    engine = PredictionModelSelectionEngine(
        minimum_samples=1,
        minimum_windows=2,
    )

    windows = [
        make_result(
            {"1X2": FakeMetrics(sample_count=10)}
        ),
        make_result(
            {"1X2": FakeMetrics(sample_count=15)}
        ),
    ]

    result = engine.evaluate(make_walk_forward(windows))

    candidate = result.market_results["1X2"].candidates[0]

    assert candidate.sample_count == 25
    assert candidate.window_count == 2


def test_uses_sample_weighted_average_for_brier_score():
    engine = PredictionModelSelectionEngine(
        minimum_samples=1,
        minimum_windows=2,
    )

    windows = [
        make_result(
            {"1X2": FakeMetrics(sample_count=10, brier_score=0.10)}
        ),
        make_result(
            {"1X2": FakeMetrics(sample_count=30, brier_score=0.30)}
        ),
    ]

    result = engine.evaluate(make_walk_forward(windows))

    candidate = result.market_results["1X2"].candidates[0]

    expected = ((10 * 0.10) + (30 * 0.30)) / 40

    assert candidate.brier_score == pytest.approx(expected)


def test_uses_sample_weighted_average_for_accuracy():
    engine = PredictionModelSelectionEngine(
        minimum_samples=1,
        minimum_windows=2,
    )

    windows = [
        make_result(
            {"1X2": FakeMetrics(sample_count=10, accuracy=0.50)}
        ),
        make_result(
            {"1X2": FakeMetrics(sample_count=30, accuracy=0.70)}
        ),
    ]

    result = engine.evaluate(make_walk_forward(windows))

    candidate = result.market_results["1X2"].candidates[0]

    assert candidate.accuracy == pytest.approx(0.65)


def test_ranks_candidates_sequentially():
    engine = PredictionModelSelectionEngine(
        minimum_samples=1,
        minimum_windows=2,
    )

    windows = [
        make_result(
            {"1X2": FakeMetrics(brier_score=0.20)},
            {"1X2": FakeMetrics(brier_score=0.10)},
        ),
        make_result(
            {"1X2": FakeMetrics(brier_score=0.20)},
            {"1X2": FakeMetrics(brier_score=0.10)},
        ),
    ]

    result = engine.evaluate(make_walk_forward(windows))

    candidates = result.market_results["1X2"].candidates

    assert candidates[0].model_name == "Dixon-Coles"
    assert candidates[0].rank == 1
    assert candidates[1].model_name == "Poisson"
    assert candidates[1].rank == 2


def test_log_loss_breaks_brier_tie():
    engine = PredictionModelSelectionEngine(
        minimum_samples=1,
        minimum_windows=2,
    )

    windows = [
        make_result(
            {"1X2": FakeMetrics(brier_score=0.20, log_loss=0.50)},
            {"1X2": FakeMetrics(brier_score=0.20, log_loss=0.40)},
        ),
        make_result(
            {"1X2": FakeMetrics(brier_score=0.20, log_loss=0.50)},
            {"1X2": FakeMetrics(brier_score=0.20, log_loss=0.40)},
        ),
    ]

    result = engine.evaluate(make_walk_forward(windows))

    assert result.selected_models["1X2"] == "Dixon-Coles"


def test_calibration_error_breaks_brier_and_log_loss_tie():
    engine = PredictionModelSelectionEngine(
        minimum_samples=1,
        minimum_windows=2,
    )

    windows = [
        make_result(
            {
                "1X2": FakeMetrics(
                    brier_score=0.20,
                    log_loss=0.50,
                    expected_calibration_error=0.08,
                )
            },
            {
                "1X2": FakeMetrics(
                    brier_score=0.20,
                    log_loss=0.50,
                    expected_calibration_error=0.03,
                )
            },
        ),
        make_result(
            {
                "1X2": FakeMetrics(
                    brier_score=0.20,
                    log_loss=0.50,
                    expected_calibration_error=0.08,
                )
            },
            {
                "1X2": FakeMetrics(
                    brier_score=0.20,
                    log_loss=0.50,
                    expected_calibration_error=0.03,
                )
            },
        ),
    ]

    result = engine.evaluate(make_walk_forward(windows))

    assert result.selected_models["1X2"] == "Dixon-Coles"


def test_accuracy_breaks_all_previous_ties():
    engine = PredictionModelSelectionEngine(
        minimum_samples=1,
        minimum_windows=2,
    )

    windows = [
        make_result(
            {
                "1X2": FakeMetrics(
                    brier_score=0.20,
                    log_loss=0.50,
                    expected_calibration_error=0.05,
                    accuracy=0.60,
                )
            },
            {
                "1X2": FakeMetrics(
                    brier_score=0.20,
                    log_loss=0.50,
                    expected_calibration_error=0.05,
                    accuracy=0.70,
                )
            },
        ),
        make_result(
            {
                "1X2": FakeMetrics(
                    brier_score=0.20,
                    log_loss=0.50,
                    expected_calibration_error=0.05,
                    accuracy=0.60,
                )
            },
            {
                "1X2": FakeMetrics(
                    brier_score=0.20,
                    log_loss=0.50,
                    expected_calibration_error=0.05,
                    accuracy=0.70,
                )
            },
        ),
    ]

    result = engine.evaluate(make_walk_forward(windows))

    assert result.selected_models["1X2"] == "Dixon-Coles"


@pytest.mark.parametrize(
    "metrics",
    [
        FakeMetrics(sample_count=0),
        FakeMetrics(sample_count=-1),
        FakeMetrics(sample_count=True),
        FakeMetrics(accuracy=-0.1),
        FakeMetrics(accuracy=1.1),
        FakeMetrics(accuracy=float("nan")),
        FakeMetrics(brier_score=-0.1),
        FakeMetrics(brier_score=float("inf")),
        FakeMetrics(log_loss=-0.1),
        FakeMetrics(log_loss=float("nan")),
        FakeMetrics(expected_calibration_error=-0.1),
        FakeMetrics(expected_calibration_error=float("inf")),
    ],
)
def test_invalid_metrics_are_excluded(metrics):
    engine = PredictionModelSelectionEngine(
        minimum_samples=1,
        minimum_windows=1,
    )

    result = engine.evaluate(
        make_walk_forward([
            make_result({"1X2": metrics})
        ])
    )

    assert "1X2" not in result.selected_models
    assert any(
        "No valid model" in warning
        for warning in result.warnings
    ) or "1X2" in result.market_results


def test_missing_market_metrics_do_not_create_candidate():
    engine = PredictionModelSelectionEngine(
        minimum_samples=1,
        minimum_windows=1,
    )

    result = engine.evaluate(
        make_walk_forward([
            make_result({"1X2": None})
        ])
    )

    assert "1X2" not in result.selected_models


def test_invalid_window_is_reported():
    engine = PredictionModelSelectionEngine()

    result = engine.evaluate(
        make_walk_forward([
            SimpleNamespace()
        ])
    )

    assert any(
        "model_results" in warning
        for warning in result.warnings
    )


def test_non_dictionary_model_results_are_reported():
    engine = PredictionModelSelectionEngine()

    result = engine.evaluate(
        make_walk_forward([
            SimpleNamespace(model_results=[])
        ])
    )

    assert any(
        "must be a dictionary" in warning
        for warning in result.warnings
    )


def test_missing_markets_field_is_reported():
    engine = PredictionModelSelectionEngine()

    result = engine.evaluate(
        make_walk_forward([
            FakeWindow(
                model_results={"Poisson": SimpleNamespace()}
            )
        ])
    )

    assert any(
        "no markets" in warning
        for warning in result.warnings
    )


def test_result_contains_configuration():
    engine = PredictionModelSelectionEngine(
        minimum_samples=40,
        minimum_windows=3,
    )

    result = engine.evaluate(make_walk_forward([]))

    assert result.minimum_samples == 40
    assert result.minimum_windows == 3


def test_market_result_contains_candidate_details():
    engine = PredictionModelSelectionEngine(
        minimum_samples=1,
        minimum_windows=2,
    )

    windows = [
        make_result({"BTTS": FakeMetrics()}),
        make_result({"BTTS": FakeMetrics()}),
    ]

    result = engine.evaluate(make_walk_forward(windows))

    market_result = result.market_results["BTTS"]

    assert isinstance(market_result, MarketModelSelection)
    assert market_result.market == "BTTS"
    assert market_result.selected_model == "Poisson"
    assert len(market_result.candidates) == 1
    assert isinstance(
        market_result.candidates[0],
        ModelMarketPerformance,
    )


def test_candidate_metrics_are_non_negative():
    engine = PredictionModelSelectionEngine(
        minimum_samples=1,
        minimum_windows=2,
    )

    windows = [
        make_result({"1X2": FakeMetrics()}),
        make_result({"1X2": FakeMetrics()}),
    ]

    result = engine.evaluate(make_walk_forward(windows))
    candidate = result.market_results["1X2"].candidates[0]

    assert candidate.brier_score >= 0
    assert candidate.log_loss >= 0
    assert candidate.expected_calibration_error >= 0
    assert 0 <= candidate.accuracy <= 1


def test_model_name_tie_break_is_deterministic():
    engine = PredictionModelSelectionEngine(
        minimum_samples=1,
        minimum_windows=2,
    )

    identical = FakeMetrics()

    windows = [
        FakeWindow(
            model_results={
                "Zulu": FakeBacktestResult({"1X2": identical}),
                "Alpha": FakeBacktestResult({"1X2": identical}),
            }
        ),
        FakeWindow(
            model_results={
                "Zulu": FakeBacktestResult({"1X2": identical}),
                "Alpha": FakeBacktestResult({"1X2": identical}),
            }
        ),
    ]

    result = engine.evaluate(make_walk_forward(windows))

    assert result.selected_models["1X2"] == "Alpha"
