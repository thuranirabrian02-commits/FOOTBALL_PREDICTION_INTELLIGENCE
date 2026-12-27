
from datetime import date, datetime, timezone
from types import SimpleNamespace

import pytest

from python.fixture_analysis.daily_analysis_orchestration_engine import (
    DailyAnalysisOrchestrationEngine,
    DailyAnalysisOrchestrationError,
)


class FakeDiscoveryEngine:
    def __init__(self, fixtures=None):
        self.fixtures = fixtures or []
        self.calls = []

    def analyze(self, fixtures, *, target_date):
        self.calls.append((list(fixtures), target_date))
        return SimpleNamespace(
            fixtures=tuple(self.fixtures),
            warnings=(),
        )


class FakeFreshnessEngine:
    def __init__(self, status="READY", warnings=()):
        self.status = status
        self.warning_messages = warnings
        self.calls = []

    def analyze(self, records, *, as_of):
        self.calls.append((list(records), as_of))
        return SimpleNamespace(
            status=self.status,
            warnings=self.warning_messages,
        )


class FakePrioritisationEngine:
    def __init__(self, items=None):
        self.items = items or []
        self.calls = []

    def analyze(self, candidates):
        self.calls.append(list(candidates))
        return SimpleNamespace(
            candidates=tuple(self.items),
            warnings=(),
        )


def make_fixture(fixture_id="F1"):
    return SimpleNamespace(
        fixture_id=fixture_id,
        competition="Premier League",
        home_team="Arsenal",
        away_team="Chelsea",
        kickoff=datetime(2026, 12, 27, 15, 0, tzinfo=timezone.utc),
        status="SCHEDULED",
    )


def make_candidate(fixture_id="F1"):
    return SimpleNamespace(fixture_id=fixture_id)


def make_priority(fixture_id="F1", status="PRIORITIZED"):
    return SimpleNamespace(
        fixture_id=fixture_id,
        status=status,
    )


def make_engine(
    *,
    freshness_status="READY",
    priorities=None,
    fixtures=None,
    continue_on_fixture_error=True,
):
    discovery = FakeDiscoveryEngine(
        fixtures=fixtures if fixtures is not None else [make_fixture()]
    )
    freshness = FakeFreshnessEngine(status=freshness_status)
    prioritisation = FakePrioritisationEngine(
        items=priorities if priorities is not None else [make_priority()]
    )

    engine = DailyAnalysisOrchestrationEngine(
        discovery_engine=discovery,
        freshness_engine=freshness,
        prioritisation_engine=prioritisation,
        continue_on_fixture_error=continue_on_fixture_error,
    )
    return engine, discovery, freshness, prioritisation


def run_arguments(**overrides):
    arguments = {
        "fixtures": [make_fixture()],
        "freshness_records": [object()],
        "priority_candidates": [make_candidate()],
        "target_date": "2026-12-27",
        "as_of": datetime(2026, 12, 27, 10, 0),
    }
    arguments.update(overrides)
    return arguments


def successful_callbacks():
    def analyse(fixture):
        return {"fixture_id": fixture.fixture_id, "analysed": True}

    def predict(fixture, analysis):
        return {
            "fixture_id": fixture.fixture_id,
            "analysis_received": analysis["analysed"],
        }

    return analyse, predict


def test_successful_daily_workflow():
    engine, _, _, _ = make_engine()
    analyse, predict = successful_callbacks()

    result = engine.analyze(
        **run_arguments(),
        fixture_analysis_callback=analyse,
        prediction_callback=predict,
    )

    assert result.status == "COMPLETED"
    assert result.discovered_count == 1
    assert result.prioritised_count == 1
    assert result.analysed_count == 1
    assert result.predicted_count == 1
    assert result.failed_count == 0
    assert result.skipped_count == 0
    assert result.fixture_runs[0].status == "PREDICTED"


def test_target_date_is_normalised():
    engine, discovery, _, _ = make_engine()

    engine.analyze(
        **run_arguments(target_date=date(2026, 12, 27))
    )

    assert discovery.calls[0][1] == date(2026, 12, 27)


def test_as_of_is_normalised_to_utc():
    engine, _, freshness, _ = make_engine()

    engine.analyze(
        **run_arguments(
            as_of=datetime(2026, 12, 27, 10, 0)
        )
    )

    assert freshness.calls[0][1].tzinfo == timezone.utc


def test_non_utc_as_of_is_converted_to_utc():
    from datetime import timedelta

    engine, _, freshness, _ = make_engine()
    local_time = timezone(timedelta(hours=3))

    engine.analyze(
        **run_arguments(
            as_of=datetime(2026, 12, 27, 13, 0, tzinfo=local_time)
        )
    )

    assert freshness.calls[0][1] == datetime(
        2026, 12, 27, 10, 0, tzinfo=timezone.utc
    )


def test_freshness_blocked_prevents_fixture_callbacks():
    engine, _, _, _ = make_engine(freshness_status="BLOCKED")
    analyse, predict = successful_callbacks()

    result = engine.analyze(
        **run_arguments(),
        fixture_analysis_callback=analyse,
        prediction_callback=predict,
    )

    assert result.status == "BLOCKED"
    assert result.freshness_blocked is True
    assert result.analysed_count == 0
    assert result.predicted_count == 0
    assert result.skipped_count == 1
    assert result.fixture_runs[0].status == "SKIPPED_FRESHNESS_BLOCKED"


def test_no_data_freshness_status_blocks_workflow():
    engine, _, _, _ = make_engine(freshness_status="NO_DATA")

    result = engine.analyze(**run_arguments())

    assert result.status == "BLOCKED"
    assert result.freshness_blocked is True


def test_ready_with_warnings_allows_processing():
    engine, _, freshness, _ = make_engine(
        freshness_status="READY_WITH_WARNINGS"
    )
    freshness.warning_messages = ("One optional source is stale.",)
    analyse, predict = successful_callbacks()

    result = engine.analyze(
        **run_arguments(),
        fixture_analysis_callback=analyse,
        prediction_callback=predict,
    )

    assert result.status == "COMPLETED_WITH_WARNINGS"
    assert result.predicted_count == 1
    assert any("optional source is stale" in w for w in result.warnings)


def test_only_candidates_for_discovered_fixtures_are_prioritised():
    engine, _, _, prioritisation = make_engine()

    arguments = run_arguments(
        priority_candidates=[
            make_candidate("F1"),
            make_candidate("NOT_DISCOVERED"),
        ]
    )

    result = engine.analyze(**arguments)

    assert len(prioritisation.calls[0]) == 1
    assert prioritisation.calls[0][0].fixture_id == "F1"
    assert result.prioritised_count == 1
    assert any("did not match" in warning for warning in result.warnings)


def test_non_prioritised_fixture_is_not_analysed():
    engine, _, _, _ = make_engine(
        priorities=[make_priority(status="REVIEW")]
    )
    analyse, predict = successful_callbacks()

    result = engine.analyze(
        **run_arguments(),
        fixture_analysis_callback=analyse,
        prediction_callback=predict,
    )

    assert result.prioritised_count == 0
    assert result.analysed_count == 0
    assert result.predicted_count == 0
    assert result.status == "NO_ELIGIBLE_FIXTURES"


def test_excluded_fixture_is_not_analysed():
    engine, _, _, _ = make_engine(
        priorities=[make_priority(status="EXCLUDED")]
    )

    result = engine.analyze(**run_arguments())

    assert result.prioritised_count == 0
    assert result.status == "NO_ELIGIBLE_FIXTURES"


def test_analysis_callback_failure_is_recorded():
    engine, _, _, _ = make_engine()

    def analyse(_fixture):
        raise RuntimeError("analysis failed")

    def predict(_fixture, _analysis):
        raise AssertionError("Prediction must not run.")

    result = engine.analyze(
        **run_arguments(),
        fixture_analysis_callback=analyse,
        prediction_callback=predict,
    )

    assert result.status == "FAILED"
    assert result.failed_count == 1
    assert result.predicted_count == 0
    assert result.fixture_runs[0].status == "FAILED"
    assert "analysis failed" in result.fixture_runs[0].error


def test_prediction_callback_failure_is_recorded():
    engine, _, _, _ = make_engine()

    def analyse(_fixture):
        return {"ready": True}

    def predict(_fixture, _analysis):
        raise RuntimeError("prediction failed")

    result = engine.analyze(
        **run_arguments(),
        fixture_analysis_callback=analyse,
        prediction_callback=predict,
    )

    assert result.status == "FAILED"
    assert result.analysed_count == 1
    assert result.predicted_count == 0
    assert result.failed_count == 1


def test_continues_after_fixture_failure_by_default():
    fixtures = [make_fixture("F1"), make_fixture("F2")]
    priorities = [
        make_priority("F1"),
        make_priority("F2"),
    ]
    engine, _, _, _ = make_engine(
        fixtures=fixtures,
        priorities=priorities,
    )

    def analyse(fixture):
        if fixture.fixture_id == "F1":
            raise RuntimeError("first fixture failed")
        return {"ok": True}

    def predict(fixture, _analysis):
        return {"fixture_id": fixture.fixture_id}

    result = engine.analyze(
        **run_arguments(
            fixtures=fixtures,
            priority_candidates=[
                make_candidate("F1"),
                make_candidate("F2"),
            ],
        ),
        fixture_analysis_callback=analyse,
        prediction_callback=predict,
    )

    assert result.failed_count == 1
    assert result.predicted_count == 1
    assert result.status == "PARTIAL_SUCCESS"


def test_can_stop_after_first_fixture_failure():
    fixtures = [make_fixture("F1"), make_fixture("F2")]
    priorities = [
        make_priority("F1"),
        make_priority("F2"),
    ]
    engine, _, _, _ = make_engine(
        fixtures=fixtures,
        priorities=priorities,
        continue_on_fixture_error=False,
    )

    def analyse(_fixture):
        raise RuntimeError("stop")

    def predict(_fixture, _analysis):
        return None

    result = engine.analyze(
        **run_arguments(
            fixtures=fixtures,
            priority_candidates=[
                make_candidate("F1"),
                make_candidate("F2"),
            ],
        ),
        fixture_analysis_callback=analyse,
        prediction_callback=predict,
    )

    assert result.failed_count == 1
    assert result.skipped_count == 1
    assert result.fixture_runs[1].status == "SKIPPED_AFTER_FAILURE"


def test_callbacks_must_be_provided_together():
    engine, _, _, _ = make_engine()

    with pytest.raises(
        DailyAnalysisOrchestrationError,
        match="Provide both",
    ):
        engine.analyze(
            **run_arguments(),
            fixture_analysis_callback=lambda fixture: fixture,
        )


def test_callbacks_are_optional():
    engine, _, _, _ = make_engine()

    result = engine.analyze(**run_arguments())

    assert result.status == "PRIORITISED_ONLY"
    assert result.prioritised_count == 1
    assert result.skipped_count == 1
    assert result.predicted_count == 0


def test_no_discovered_fixtures():
    engine, _, _, _ = make_engine(fixtures=[])

    result = engine.analyze(**run_arguments())

    assert result.status == "NO_FIXTURES"
    assert result.discovered_count == 0
    assert result.prioritised_count == 0


def test_no_candidates_for_discovered_fixtures():
    engine, _, _, _ = make_engine(priorities=[])

    result = engine.analyze(
        **run_arguments(priority_candidates=[])
    )

    assert result.status == "NO_ELIGIBLE_FIXTURES"
    assert result.prioritised_count == 0


def test_discovery_warnings_are_preserved():
    engine, discovery, _, _ = make_engine()
    discovery.analyze = lambda fixtures, target_date: SimpleNamespace(
        fixtures=(make_fixture(),),
        warnings=("Discovery warning.",),
    )

    result = engine.analyze(**run_arguments())

    assert any("Discovery warning" in w for w in result.warnings)


def test_invalid_target_date_is_rejected():
    engine, _, _, _ = make_engine()

    with pytest.raises(DailyAnalysisOrchestrationError):
        engine.analyze(**run_arguments(target_date="27-12-2026"))


def test_datetime_target_date_is_rejected():
    engine, _, _, _ = make_engine()

    with pytest.raises(DailyAnalysisOrchestrationError):
        engine.analyze(
            **run_arguments(
                target_date=datetime(2026, 12, 27)
            )
        )


def test_invalid_as_of_is_rejected():
    engine, _, _, _ = make_engine()

    with pytest.raises(DailyAnalysisOrchestrationError):
        engine.analyze(**run_arguments(as_of="2026-12-27"))


def test_invalid_callback_is_rejected():
    engine, _, _, _ = make_engine()

    with pytest.raises(
        DailyAnalysisOrchestrationError,
        match="fixture_analysis_callback must be callable",
    ):
        engine.analyze(
            **run_arguments(),
            fixture_analysis_callback="not callable",
            prediction_callback=lambda fixture, result: result,
        )


def test_invalid_engine_dependency_is_rejected():
    with pytest.raises(
        DailyAnalysisOrchestrationError,
        match="discovery_engine",
    ):
        DailyAnalysisOrchestrationEngine(
            discovery_engine=object(),
            freshness_engine=FakeFreshnessEngine(),
            prioritisation_engine=FakePrioritisationEngine(),
        )


def test_invalid_continue_on_error_setting_is_rejected():
    with pytest.raises(DailyAnalysisOrchestrationError):
        DailyAnalysisOrchestrationEngine(
            discovery_engine=FakeDiscoveryEngine(),
            freshness_engine=FakeFreshnessEngine(),
            prioritisation_engine=FakePrioritisationEngine(),
            continue_on_fixture_error="yes",
        )


def test_summary_counts_multiple_fixtures():
    fixtures = [make_fixture("F1"), make_fixture("F2")]
    priorities = [
        make_priority("F1"),
        make_priority("F2"),
    ]
    engine, _, _, _ = make_engine(
        fixtures=fixtures,
        priorities=priorities,
    )
    analyse, predict = successful_callbacks()

    result = engine.analyze(
        **run_arguments(
            fixtures=fixtures,
            priority_candidates=[
                make_candidate("F1"),
                make_candidate("F2"),
            ],
        ),
        fixture_analysis_callback=analyse,
        prediction_callback=predict,
    )

    assert result.discovered_count == 2
    assert result.prioritised_count == 2
    assert result.analysed_count == 2
    assert result.predicted_count == 2
    assert result.status == "COMPLETED"
