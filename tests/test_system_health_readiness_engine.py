
from datetime import datetime, timezone

import pytest

from python.prediction.system_health_readiness_engine import (
    SystemHealthReadinessEngine,
    SystemHealthReadinessError,
)


AS_OF = datetime(2026, 12, 28, 10, 0, tzinfo=timezone.utc)


def healthy_components():
    return {
        component: True
        for component in SystemHealthReadinessEngine.DEFAULT_REQUIRED_COMPONENTS
    }


def fresh_sources():
    return [
        {
            "name": "football_data",
            "available": True,
            "last_updated": "2026-12-28T09:30:00+00:00",
            "maximum_age_minutes": 120,
        },
        {
            "name": "bookmaker_odds",
            "available": True,
            "last_updated": "2026-12-28T09:45:00+00:00",
            "maximum_age_minutes": 60,
        },
    ]


def valid_prediction_evidence():
    return {
        "backtest_completed": True,
        "sample_size": 500,
        "out_of_sample": True,
        "calibration_available": True,
    }


def valid_pipeline_result():
    return {
        "status": "SUCCESS",
        "successful_fixture_count": 12,
        "failed_fixture_count": 0,
    }


def valid_risk_result():
    return {
        "status": "APPROVED",
        "approved": True,
    }


def run_valid_assessment(**overrides):
    arguments = {
        "component_statuses": healthy_components(),
        "data_sources": fresh_sources(),
        "prediction_evidence": valid_prediction_evidence(),
        "pipeline_result": valid_pipeline_result(),
        "risk_control_result": valid_risk_result(),
        "as_of": AS_OF,
    }
    arguments.update(overrides)

    engine = SystemHealthReadinessEngine()
    return engine.analyze(**arguments)


def test_all_healthy_inputs_produce_ready_status():
    result = run_valid_assessment()

    assert result.readiness_status == "READY"
    assert result.ready is True
    assert result.critical_failures == 0
    assert result.failed_checks == 0
    assert result.warning_checks == 0


def test_missing_required_component_blocks_readiness():
    components = healthy_components()
    del components["prediction"]

    result = run_valid_assessment(
        component_statuses=components
    )

    assert result.readiness_status == "NOT_READY"
    assert result.ready is False
    assert result.critical_failures >= 1
    assert any(
        "prediction" in reason
        for reason in result.blocking_reasons
    )


def test_unavailable_data_source_blocks_readiness():
    sources = fresh_sources()
    sources[0]["available"] = False

    result = run_valid_assessment(data_sources=sources)

    assert result.readiness_status == "NOT_READY"
    assert any(
        "unavailable" in reason.lower()
        for reason in result.blocking_reasons
    )


def test_stale_data_source_blocks_readiness():
    sources = fresh_sources()
    sources[0]["last_updated"] = "2026-12-27T00:00:00+00:00"

    result = run_valid_assessment(data_sources=sources)

    assert result.readiness_status == "NOT_READY"
    assert any(
        "stale" in reason.lower()
        for reason in result.blocking_reasons
    )


def test_insufficient_backtest_sample_blocks_readiness():
    evidence = valid_prediction_evidence()
    evidence["sample_size"] = 50

    result = run_valid_assessment(
        prediction_evidence=evidence
    )

    assert result.readiness_status == "NOT_READY"
    assert any(
        "sample size" in reason.lower()
        for reason in result.blocking_reasons
    )


def test_missing_calibration_evidence_blocks_readiness():
    evidence = valid_prediction_evidence()
    evidence["calibration_available"] = False

    result = run_valid_assessment(
        prediction_evidence=evidence
    )

    assert result.readiness_status == "NOT_READY"
    assert any(
        "calibration" in reason.lower()
        for reason in result.blocking_reasons
    )


def test_missing_out_of_sample_evidence_blocks_readiness():
    evidence = valid_prediction_evidence()
    evidence["out_of_sample"] = False

    result = run_valid_assessment(
        prediction_evidence=evidence
    )

    assert result.readiness_status == "NOT_READY"
    assert any(
        "out-of-sample" in reason.lower()
        for reason in result.blocking_reasons
    )


def test_unapproved_risk_controls_block_readiness():
    result = run_valid_assessment(
        risk_control_result={
            "status": "REJECTED",
            "approved": False,
        }
    )

    assert result.readiness_status == "NOT_READY"
    assert any(
        "risk-control approval" in reason.lower()
        for reason in result.blocking_reasons
    )


def test_pipeline_fixture_failures_produce_degraded_status():
    pipeline = {
        "status": "PARTIAL",
        "successful_fixture_count": 10,
        "failed_fixture_count": 2,
    }

    result = run_valid_assessment(
        pipeline_result=pipeline
    )

    assert result.readiness_status == "DEGRADED"
    assert result.ready is False
    assert result.warning_checks >= 1


def test_additional_warning_produces_degraded_status():
    result = run_valid_assessment(
        additional_warnings=["Odds data requires manual review."]
    )

    assert result.readiness_status == "DEGRADED"
    assert result.ready is False
    assert "Odds data requires manual review." in result.warnings


def test_no_data_sources_blocks_readiness():
    result = run_valid_assessment(data_sources=[])

    assert result.readiness_status == "NOT_READY"
    assert result.critical_failures >= 1


def test_missing_pipeline_result_blocks_readiness():
    result = run_valid_assessment(pipeline_result=None)

    assert result.readiness_status == "NOT_READY"


def test_missing_risk_result_blocks_readiness():
    result = run_valid_assessment(risk_control_result=None)

    assert result.readiness_status == "NOT_READY"


def test_future_data_timestamp_blocks_readiness():
    sources = fresh_sources()
    sources[0]["last_updated"] = "2026-12-28T11:00:00+00:00"

    result = run_valid_assessment(data_sources=sources)

    assert result.readiness_status == "NOT_READY"
    assert any(
        "future" in reason.lower()
        for reason in result.blocking_reasons
    )


def test_invalid_sample_size_raises_error():
    evidence = valid_prediction_evidence()
    evidence["sample_size"] = -1

    with pytest.raises(SystemHealthReadinessError):
        run_valid_assessment(prediction_evidence=evidence)


def test_invalid_component_status_raises_error():
    components = healthy_components()
    components["prediction"] = {"available": "yes"}

    with pytest.raises(SystemHealthReadinessError):
        run_valid_assessment(component_statuses=components)


def test_optional_evidence_can_be_configured_as_warnings():
    engine = SystemHealthReadinessEngine(
        require_out_of_sample_backtest=False,
        require_calibration_evidence=False,
    )

    evidence = valid_prediction_evidence()
    evidence["out_of_sample"] = False
    evidence["calibration_available"] = False

    result = engine.analyze(
        component_statuses=healthy_components(),
        data_sources=fresh_sources(),
        prediction_evidence=evidence,
        pipeline_result=valid_pipeline_result(),
        risk_control_result=valid_risk_result(),
        as_of=AS_OF,
    )

    assert result.readiness_status == "DEGRADED"
    assert result.critical_failures == 0
    assert result.warning_checks == 2
