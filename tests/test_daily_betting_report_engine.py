
from datetime import datetime, timezone

import json
import pytest

from python.prediction.daily_betting_report_engine import (
    DailyBettingReportEngine,
    DailyBettingReportError,
)


@pytest.fixture
def engine():
    return DailyBettingReportEngine()


def test_engine_initializes():
    engine = DailyBettingReportEngine()

    assert engine.include_rejected_opportunities is True
    assert engine.include_candidate_details is True
    assert engine.maximum_items_per_section == 100


@pytest.mark.parametrize(
    "kwargs",
    [
        {"include_rejected_opportunities": 1},
        {"include_candidate_details": "yes"},
        {"maximum_items_per_section": 0},
        {"maximum_items_per_section": True},
        {"maximum_items_per_section": 1.5},
    ],
)
def test_invalid_configuration_is_rejected(kwargs):
    with pytest.raises(DailyBettingReportError):
        DailyBettingReportEngine(**kwargs)


def test_empty_inputs_produce_no_bet_report(engine):
    result = engine.analyze(
        target_date="2026-12-28",
    )

    assert result.target_date == "2026-12-28"
    assert result.overall_status == "NO_BET"
    assert result.approved_count == 0
    assert result.markdown
    assert result.json_data


def test_report_contains_all_expected_sections(engine):
    result = engine.analyze(
        target_date="2026-12-28",
    )

    names = [section.name for section in result.sections]

    assert names == [
        "Fixture discovery and analysis",
        "Prediction results",
        "Betting opportunities",
        "Accumulator assessments",
        "Daily portfolio",
        "Daily risk control",
        "Final betting decisions",
    ]


def test_report_uses_supplied_generation_time(engine):
    generated_at = datetime(
        2026, 12, 28, 8, 30,
        tzinfo=timezone.utc,
    )

    result = engine.analyze(
        target_date="2026-12-28",
        generated_at=generated_at,
    )

    assert result.generated_at == generated_at.isoformat()
    assert result.report_date == "2026-12-28"


def test_fixture_and_prediction_counts_are_reported(engine):
    result = engine.analyze(
        target_date="2026-12-28",
        fixture_result={
            "fixture_count": 12,
            "fixtures": [{"fixture_id": "f1"}],
        },
        prediction_result={
            "prediction_count": 10,
            "predictions": [{"fixture_id": "f1"}],
        },
    )

    assert result.fixture_count == 12
    assert result.prediction_count == 10


def test_fixture_count_can_use_discovered_count(engine):
    result = engine.analyze(
        target_date="2026-12-28",
        fixture_result={
            "discovered_count": 7,
            "fixtures": [],
        },
    )

    assert result.fixture_count == 7


def test_screening_opportunities_are_reported(engine):
    result = engine.analyze(
        target_date="2026-12-28",
        screening_result={
            "status": "COMPLETED",
            "opportunities": {
                "1X2": {
                    "home_win": {
                        "status": "QUALIFIED",
                        "expected_value": 0.12,
                        "decimal_odds": 2.0,
                    },
                    "draw": {
                        "status": "REJECTED",
                        "expected_value": -0.1,
                    },
                }
            },
        },
    )

    section = next(
        item for item in result.sections
        if item.name == "Betting opportunities"
    )

    assert section.item_count == 2
    assert len(section.items) == 2
    assert section.items[0]["market"] == "1X2"


def test_rejected_opportunities_can_be_hidden():
    engine = DailyBettingReportEngine(
        include_rejected_opportunities=False
    )

    result = engine.analyze(
        target_date="2026-12-28",
        screening_result={
            "opportunities": {
                "1X2": {
                    "home_win": {"status": "QUALIFIED"},
                    "draw": {"status": "REJECTED"},
                }
            }
        },
    )

    section = next(
        item for item in result.sections
        if item.name == "Betting opportunities"
    )

    assert section.item_count == 2
    assert len(section.items) == 1


def test_candidate_details_can_be_disabled():
    engine = DailyBettingReportEngine(
        include_candidate_details=False
    )

    result = engine.analyze(
        target_date="2026-12-28",
        fixture_result={
            "fixtures": [{"fixture_id": "f1"}]
        },
        prediction_result={
            "predictions": [{"fixture_id": "f1"}]
        },
    )

    fixture_section = result.sections[0]

    assert fixture_section.item_count == 1
    assert fixture_section.items == []


def test_final_approved_decision_produces_approved_report(engine):
    result = engine.analyze(
        target_date="2026-12-28",
        final_decision_result={
            "status": "APPROVED",
            "approved_count": 1,
            "rejected_count": 0,
            "decisions": [
                {
                    "decision_type": "SINGLE",
                    "fixture_ids": ["f1"],
                    "market": "1X2",
                    "outcome": "home_win",
                    "approved_stake": 5.0,
                }
            ],
        },
    )

    assert result.overall_status == "APPROVED"
    assert result.approved_count == 1


def test_no_bet_decision_produces_no_bet_report(engine):
    result = engine.analyze(
        target_date="2026-12-28",
        final_decision_result={
            "status": "NO_BET",
            "approved_count": 0,
            "rejected_count": 3,
            "decisions": [],
        },
    )

    assert result.overall_status == "NO_BET"
    assert result.approved_count == 0


def test_unavailable_final_decision_requires_review(engine):
    result = engine.analyze(
        target_date="2026-12-28",
    )

    assert result.overall_status == "NO_BET"
    assert any(
        "Final betting decision" in warning
        for warning in result.warnings
    )


def test_warnings_are_included(engine):
    result = engine.analyze(
        target_date="2026-12-28",
        fixture_result={
            "fixtures": [],
            "warnings": ["Fixture source incomplete."],
        },
        additional_warnings=["Manual data check required."],
    )

    assert "Fixture source incomplete." in result.warnings
    assert "Manual data check required." in result.warnings


def test_markdown_contains_daily_summary(engine):
    result = engine.analyze(
        target_date="2026-12-28",
    )

    assert "# Daily Betting Intelligence Report" in result.markdown
    assert "## Daily Summary" in result.markdown
    assert "## Final betting decisions" in result.markdown


def test_json_output_is_valid(engine):
    result = engine.analyze(
        target_date="2026-12-28",
    )

    data = json.loads(result.json_data)

    assert data["target_date"] == "2026-12-28"
    assert data["overall_status"] == "NO_BET"
    assert len(data["sections"]) == 7


@pytest.mark.parametrize(
    "target_date",
    [
        "28-12-2026",
        "2026/12/28",
        "",
        20261228,
        None,
    ],
)
def test_invalid_target_date_is_rejected(engine, target_date):
    with pytest.raises(DailyBettingReportError):
        engine.analyze(target_date=target_date)


def test_timezone_naive_generation_time_is_rejected(engine):
    with pytest.raises(DailyBettingReportError):
        engine.analyze(
            target_date="2026-12-28",
            generated_at=datetime(2026, 12, 28, 8, 30),
        )


def test_invalid_additional_warnings_are_rejected(engine):
    with pytest.raises(DailyBettingReportError):
        engine.analyze(
            target_date="2026-12-28",
            additional_warnings="not a list",
        )


def test_negative_report_counts_are_rejected(engine):
    with pytest.raises(DailyBettingReportError):
        engine.analyze(
            target_date="2026-12-28",
            fixture_result={"fixture_count": -1},
        )


def test_invalid_opportunities_collection_is_rejected(engine):
    with pytest.raises(DailyBettingReportError):
        engine.analyze(
            target_date="2026-12-28",
            screening_result={
                "opportunities": ["invalid"]
            },
        )


def test_item_limit_is_respected():
    engine = DailyBettingReportEngine(
        maximum_items_per_section=2
    )

    result = engine.analyze(
        target_date="2026-12-28",
        fixture_result={
            "fixtures": [
                {"fixture_id": "f1"},
                {"fixture_id": "f2"},
                {"fixture_id": "f3"},
            ]
        },
    )

    assert result.sections[0].item_count == 3
    assert len(result.sections[0].items) == 2
