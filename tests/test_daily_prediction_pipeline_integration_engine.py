
from dataclasses import dataclass, field
from datetime import datetime

import pytest

from python.prediction.daily_prediction_pipeline_integration_engine import (
    DailyPredictionPipelineIntegrationEngine,
    DailyPredictionPipelineIntegrationError,
)


@dataclass
class FakeFixture:
    fixture_id: str


@dataclass
class FakeFixtureRun:
    fixture_id: str
    fixture: object
    analysis_result: object
    prediction_result: object
    status: str = "PROCESSED"
    warnings: list = field(default_factory=list)
    error: str | None = None


@dataclass
class FakeOrchestrationResult:
    fixture_runs: list
    discovered_count: int
    analysed_count: int
    predicted_count: int
    failed_count: int
    skipped_count: int
    status: str = "COMPLETED"


class FakeOrchestrationEngine:
    def analyze(
        self,
        fixtures,
        freshness_records,
        priority_candidates,
        *,
        target_date,
        as_of,
        fixture_analysis_callback=None,
        prediction_callback=None,
    ):
        runs = []

        for fixture in fixtures:
            analysis = fixture_analysis_callback(fixture)
            prediction = prediction_callback(fixture, analysis)

            runs.append(
                FakeFixtureRun(
                    fixture_id=fixture.fixture_id,
                    fixture=fixture,
                    analysis_result=analysis,
                    prediction_result=prediction,
                )
            )

        return FakeOrchestrationResult(
            fixture_runs=runs,
            discovered_count=len(fixtures),
            analysed_count=len(fixtures),
            predicted_count=len(fixtures),
            failed_count=0,
            skipped_count=0,
        )


class FakeReportEngine:
    def __init__(self):
        self.received = None

    def analyze(self, **kwargs):
        self.received = kwargs
        return {
            "status": "REPORT_GENERATED",
            "fixture_count": len(
                kwargs.get("prediction_result", [])
            ),
        }


def make_engine(
    *,
    fixtures=None,
    portfolio_callback=None,
    stake_callback=None,
    risk_callback=None,
    decision_callback=None,
    report_engine=None,
):
    return DailyPredictionPipelineIntegrationEngine(
        orchestration_engine=FakeOrchestrationEngine(),
        fixture_analysis_callback=lambda fixture: {
            "fixture_id": fixture.fixture_id,
            "status": "ANALYSED",
        },
        fixture_pipeline_callback=lambda fixture, analysis: {
            "fixture_id": fixture.fixture_id,
            "status": "QUALIFIED",
            "analysis": analysis,
        },
        portfolio_callback=portfolio_callback,
        stake_callback=stake_callback,
        risk_control_callback=risk_callback,
        decision_callback=decision_callback,
        report_engine=report_engine,
    )


def test_pipeline_processes_fixtures():
    engine = make_engine()

    fixtures = [
        FakeFixture("FIX-001"),
        FakeFixture("FIX-002"),
    ]

    result = engine.analyze(
        fixtures,
        [],
        [],
        target_date="2026-12-28",
        as_of=datetime(2026, 12, 28, 10, 0),
    )

    assert result.discovered_count == 2
    assert result.processed_count == 2
    assert result.failed_count == 0
    assert result.qualified_fixture_count == 2
    assert result.status == "REVIEW_REQUIRED"


def test_fixture_ids_are_preserved():
    engine = make_engine()

    fixtures = [
        FakeFixture("ARS-CHE-001"),
        FakeFixture("LIV-EVE-002"),
    ]

    result = engine.analyze(
        fixtures,
        [],
        [],
        target_date="2026-12-28",
        as_of=datetime(2026, 12, 28, 10, 0),
    )

    ids = [run.fixture_id for run in result.fixture_runs]

    assert ids == ["ARS-CHE-001", "LIV-EVE-002"]


def test_portfolio_and_later_stages_are_connected():
    received = {}

    def portfolio_callback(results):
        received["portfolio_input"] = results
        return {"status": "PORTFOLIO_READY"}

    def stake_callback(portfolio, results):
        received["stake_portfolio"] = portfolio
        return {"status": "STAKE_RECOMMENDED"}

    def risk_callback(stake, portfolio):
        received["risk_stake"] = stake
        return {"status": "APPROVED"}

    def decision_callback(risk, portfolio, stake):
        received["decision_risk"] = risk
        return {"status": "APPROVED"}

    engine = make_engine(
        portfolio_callback=portfolio_callback,
        stake_callback=stake_callback,
        risk_callback=risk_callback,
        decision_callback=decision_callback,
    )

    result = engine.analyze(
        [FakeFixture("FIX-001")],
        [],
        [],
        target_date="2026-12-28",
        as_of=datetime(2026, 12, 28, 10, 0),
    )

    assert result.portfolio_result["status"] == "PORTFOLIO_READY"
    assert result.stake_result["status"] == "STAKE_RECOMMENDED"
    assert result.risk_control_result["status"] == "APPROVED"
    assert result.final_decision_result["status"] == "APPROVED"
    assert result.status == "DECISIONS_APPROVED"
    assert received["decision_risk"]["status"] == "APPROVED"


def test_no_bet_is_preserved():
    engine = make_engine(
        portfolio_callback=lambda results: {"status": "NO_BET"},
        stake_callback=lambda portfolio, results: {
            "status": "NO_STAKE"
        },
        risk_callback=lambda stake, portfolio: {
            "status": "NO_BET"
        },
        decision_callback=lambda risk, portfolio, stake: {
            "status": "NO_BET"
        },
    )

    result = engine.analyze(
        [FakeFixture("FIX-001")],
        [],
        [],
        target_date="2026-12-28",
        as_of=datetime(2026, 12, 28, 10, 0),
    )

    assert result.status == "NO_BET"


def test_report_engine_receives_pipeline_results():
    report = FakeReportEngine()
    engine = make_engine(report_engine=report)

    result = engine.analyze(
        [FakeFixture("FIX-001")],
        [],
        [],
        target_date="2026-12-28",
        as_of=datetime(2026, 12, 28, 10, 0),
    )

    assert result.report_result["status"] == "REPORT_GENERATED"
    assert report.received is not None
    assert report.received["target_date"] == "2026-12-28"
    assert len(report.received["prediction_result"]) == 1


def test_invalid_fixture_id_is_rejected():
    engine = make_engine()

    with pytest.raises(DailyPredictionPipelineIntegrationError):
        engine.analyze(
            [{"fixture_id": ""}],
            [],
            [],
            target_date="2026-12-28",
            as_of=datetime(2026, 12, 28, 10, 0),
        )


def test_invalid_as_of_is_rejected():
    engine = make_engine()

    with pytest.raises(DailyPredictionPipelineIntegrationError):
        engine.analyze(
            [],
            [],
            [],
            target_date="2026-12-28",
            as_of="2026-12-28T10:00:00",
        )


def test_missing_optional_stages_are_reported():
    engine = make_engine()

    result = engine.analyze(
        [FakeFixture("FIX-001")],
        [],
        [],
        target_date="2026-12-28",
        as_of=datetime(2026, 12, 28, 10, 0),
    )

    assert any("Portfolio selection" in warning for warning in result.warnings)
    assert any("Stake management" in warning for warning in result.warnings)
    assert any("Risk control" in warning for warning in result.warnings)
    assert any("Final betting decision" in warning for warning in result.warnings)
