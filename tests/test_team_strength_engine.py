
from types import SimpleNamespace

import pandas as pd
import pytest

import python.fixture_analysis.team_strength_engine as module
from python.fixture_analysis.team_strength_engine import (
    TeamStrengthEngine,
    TeamStrengthError,
    TeamStrengthResult,
)


def make_matches():
    return pd.DataFrame(
        {
            "Date": pd.date_range("2026-01-01", periods=8, freq="7D"),
            "HomeTeam": [
                "Arsenal", "Chelsea", "Arsenal", "Liverpool",
                "Arsenal", "Everton", "Arsenal", "Newcastle",
            ],
            "AwayTeam": [
                "Chelsea", "Arsenal", "Liverpool", "Arsenal",
                "Everton", "Arsenal", "Newcastle", "Arsenal",
            ],
            "FTHG": [2, 1, 3, 0, 2, 1, 1, 0],
            "FTAG": [0, 2, 1, 1, 1, 2, 0, 2],
        }
    )


def make_result(
    *,
    attack_score=0.8,
    vulnerability_score=0.2,
    consistency_score=0.7,
    opponent_performance=0.0,
    average_opponent_strength=0.6,
    sufficient=True,
    matches=6,
):
    return SimpleNamespace(
        attack_strength_score=attack_score,
        defensive_vulnerability_score=vulnerability_score,
        consistency_score=consistency_score,
        opponent_adjusted_performance=opponent_performance,
        average_opponent_strength=average_opponent_strength,
        sufficient_data=sufficient,
        matches_analyzed=matches,
        total_matches=matches,
        summary=lambda: {"matches_analyzed": matches},
    )


def install_fake_engines(
    monkeypatch,
    *,
    attack=None,
    defense=None,
    consistency=None,
    opponent=None,
    error=None,
):
    results = {
        "attack": attack or make_result(),
        "defense": defense or make_result(),
        "consistency": consistency or make_result(),
        "opponent": opponent or make_result(),
    }

    class FakeAttackingEngine:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def analyze(self, matches, team):
            if error:
                raise error
            return results["attack"]

    class FakeDefensiveEngine:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def analyze(self, matches, team):
            return results["defense"]

    class FakeConsistencyEngine:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def analyze(self, matches, team):
            return results["consistency"]

    class FakeOpponentEngine:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def analyze(self, matches, team):
            return results["opponent"]

    monkeypatch.setattr(
        module, "AttackingStrengthEngine", FakeAttackingEngine
    )
    monkeypatch.setattr(
        module, "DefensiveVulnerabilityEngine", FakeDefensiveEngine
    )
    monkeypatch.setattr(
        module, "TeamConsistencyEngine", FakeConsistencyEngine
    )
    monkeypatch.setattr(
        module, "OpponentStrengthEngine", FakeOpponentEngine
    )

    return results


def test_engine_initializes_with_defaults():
    engine = TeamStrengthEngine()

    assert engine.max_matches == 10
    assert engine.minimum_matches == 5
    assert engine.recency_decay == 0.90


def test_custom_constructor_values_are_supported():
    engine = TeamStrengthEngine(
        max_matches=20,
        minimum_matches=8,
        recency_decay=0.85,
    )

    assert engine.max_matches == 20
    assert engine.minimum_matches == 8
    assert engine.recency_decay == 0.85


@pytest.mark.parametrize("value", [0, -1, 1.5, True, "10", None])
def test_invalid_max_matches_raise_error(value):
    with pytest.raises(TeamStrengthError):
        TeamStrengthEngine(max_matches=value)


@pytest.mark.parametrize("value", [0, -1, 1.5, True, "5", None])
def test_invalid_minimum_matches_raise_error(value):
    with pytest.raises(TeamStrengthError):
        TeamStrengthEngine(minimum_matches=value)


def test_minimum_matches_cannot_exceed_max_matches():
    with pytest.raises(TeamStrengthError):
        TeamStrengthEngine(max_matches=5, minimum_matches=6)


@pytest.mark.parametrize("value", [0, -0.1, 1.1, float("nan"), float("inf"), True])
def test_invalid_recency_decay_raise_error(value):
    with pytest.raises(TeamStrengthError):
        TeamStrengthEngine(recency_decay=value)


def test_non_dataframe_input_raises_error():
    engine = TeamStrengthEngine()

    with pytest.raises(TeamStrengthError, match="DataFrame"):
        engine.analyze([], "Arsenal")


def test_missing_required_columns_raise_error():
    engine = TeamStrengthEngine()
    data = pd.DataFrame({"HomeTeam": ["Arsenal"]})

    with pytest.raises(TeamStrengthError, match="missing required columns"):
        engine.analyze(data, "Arsenal")


def test_empty_dataframe_raises_error():
    engine = TeamStrengthEngine()
    data = pd.DataFrame(
        columns=["HomeTeam", "AwayTeam", "FTHG", "FTAG"]
    )

    with pytest.raises(TeamStrengthError, match="empty"):
        engine.analyze(data, "Arsenal")


@pytest.mark.parametrize("team", ["", " ", None, 123])
def test_invalid_team_name_raises_error(team):
    engine = TeamStrengthEngine()

    with pytest.raises(TeamStrengthError):
        engine.analyze(make_matches(), team)


def test_returns_team_strength_result(monkeypatch):
    install_fake_engines(monkeypatch)
    engine = TeamStrengthEngine()

    result = engine.analyze(make_matches(), "Arsenal")

    assert isinstance(result, TeamStrengthResult)
    assert result.team == "Arsenal"


def test_combines_component_scores_using_expected_weights(monkeypatch):
    install_fake_engines(
        monkeypatch,
        attack=make_result(attack_score=0.8),
        defense=make_result(vulnerability_score=0.2),
        consistency=make_result(consistency_score=0.7),
        opponent=make_result(opponent_performance=0.0),
    )

    result = TeamStrengthEngine().analyze(make_matches(), "Arsenal")

    # 0.8 * 0.30 + 0.8 * 0.30 + 0.7 * 0.20 + 0.5 * 0.20
    assert result.team_strength_score == 0.72


def test_defensive_resilience_is_inverse_of_vulnerability(monkeypatch):
    install_fake_engines(
        monkeypatch,
        defense=make_result(vulnerability_score=0.25),
    )

    result = TeamStrengthEngine().analyze(make_matches(), "Arsenal")

    assert result.defensive_resilience_score == 0.75


def test_zero_opponent_adjusted_performance_maps_to_half():
    score = TeamStrengthEngine._opponent_performance_score(0.0)

    assert score == 0.5


def test_positive_opponent_adjusted_performance_exceeds_half():
    score = TeamStrengthEngine._opponent_performance_score(1.0)

    assert score > 0.5


def test_negative_opponent_adjusted_performance_is_below_half():
    score = TeamStrengthEngine._opponent_performance_score(-1.0)

    assert score < 0.5


def test_opponent_adjusted_score_is_bounded():
    positive = TeamStrengthEngine._opponent_performance_score(1_000_000)
    negative = TeamStrengthEngine._opponent_performance_score(-1_000_000)

    assert 0 <= positive <= 1
    assert 0 <= negative <= 1


@pytest.mark.parametrize(
    "score",
    [-0.1, 1.1, float("nan"), float("inf"), "invalid", None],
)
def test_invalid_attack_score_raises_error(monkeypatch, score):
    install_fake_engines(
        monkeypatch,
        attack=make_result(attack_score=score),
    )

    with pytest.raises(TeamStrengthError):
        TeamStrengthEngine().analyze(make_matches(), "Arsenal")


@pytest.mark.parametrize(
    "score",
    [-0.1, 1.1, float("nan"), float("inf")],
)
def test_invalid_defensive_vulnerability_raises_error(monkeypatch, score):
    install_fake_engines(
        monkeypatch,
        defense=make_result(vulnerability_score=score),
    )

    with pytest.raises(TeamStrengthError):
        TeamStrengthEngine().analyze(make_matches(), "Arsenal")


@pytest.mark.parametrize(
    "score",
    [-0.1, 1.1, float("nan"), float("inf")],
)
def test_invalid_consistency_score_raises_error(monkeypatch, score):
    install_fake_engines(
        monkeypatch,
        consistency=make_result(consistency_score=score),
    )

    with pytest.raises(TeamStrengthError):
        TeamStrengthEngine().analyze(make_matches(), "Arsenal")


def test_insufficient_component_data_blocks_final_score(monkeypatch):
    install_fake_engines(
        monkeypatch,
        attack=make_result(sufficient=False),
    )

    result = TeamStrengthEngine().analyze(make_matches(), "Arsenal")

    assert result.sufficient_data is False
    assert result.team_strength_score is None
    assert result.strength_rating == "INSUFFICIENT_DATA"


def test_all_components_must_have_sufficient_data(monkeypatch):
    install_fake_engines(
        monkeypatch,
        defense=make_result(sufficient=False),
    )

    result = TeamStrengthEngine().analyze(make_matches(), "Arsenal")

    assert result.sufficient_data is False
    assert result.team_strength_score is None
    assert result.component_sufficiency["defensive_vulnerability"] is False


def test_minimum_match_threshold_is_enforced(monkeypatch):
    install_fake_engines(
        monkeypatch,
        attack=make_result(matches=4),
        defense=make_result(matches=4),
        consistency=make_result(matches=4),
        opponent=make_result(matches=4),
    )

    result = TeamStrengthEngine(
        max_matches=10,
        minimum_matches=5,
    ).analyze(make_matches(), "Arsenal")

    assert result.matches_analyzed == 4
    assert result.sufficient_data is False
    assert result.team_strength_score is None


def test_component_analysis_failure_is_wrapped(monkeypatch):
    install_fake_engines(
        monkeypatch,
        error=ValueError("component failure"),
    )

    with pytest.raises(TeamStrengthError, match="Component analysis failed"):
        TeamStrengthEngine().analyze(make_matches(), "Arsenal")


def test_component_sufficiency_contains_all_four_components(monkeypatch):
    install_fake_engines(monkeypatch)

    result = TeamStrengthEngine().analyze(make_matches(), "Arsenal")

    assert set(result.component_sufficiency) == {
        "attacking_strength",
        "defensive_vulnerability",
        "team_consistency",
        "opponent_strength",
    }


def test_data_quality_contains_component_counts(monkeypatch):
    install_fake_engines(monkeypatch)

    result = TeamStrengthEngine().analyze(make_matches(), "Arsenal")

    assert result.data_quality["component_count"] == 4
    assert result.data_quality["successful_component_count"] == 4
    assert result.data_quality["sufficient_data"] is True


def test_summary_returns_dictionary(monkeypatch):
    install_fake_engines(monkeypatch)

    result = TeamStrengthEngine().analyze(make_matches(), "Arsenal")
    summary = result.summary()

    assert isinstance(summary, dict)
    assert summary["team"] == "Arsenal"
    assert "team_strength_score" in summary
    assert "analyses" in summary
    assert "data_quality" in summary


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (0.90, "VERY_STRONG"),
        (0.70, "STRONG"),
        (0.55, "BALANCED"),
        (0.40, "WEAK"),
        (0.20, "VERY_WEAK"),
    ],
)
def test_strength_rating_thresholds(score, expected):
    assert TeamStrengthEngine._rating(score, True) == expected


def test_insufficient_data_rating_is_not_strength_classification():
    assert (
        TeamStrengthEngine._rating(None, False)
        == "INSUFFICIENT_DATA"
    )


def test_result_keeps_all_four_component_summaries(monkeypatch):
    install_fake_engines(monkeypatch)

    result = TeamStrengthEngine().analyze(make_matches(), "Arsenal")

    assert set(result.analyses) == {
        "attacking_strength",
        "defensive_vulnerability",
        "team_consistency",
        "opponent_strength",
    }
