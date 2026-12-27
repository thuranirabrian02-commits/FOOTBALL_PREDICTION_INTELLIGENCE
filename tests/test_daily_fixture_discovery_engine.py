
from datetime import date, datetime, timezone

import pytest

from python.fixture_analysis.daily_fixture_discovery_engine import (
    DailyFixtureDiscoveryEngine,
    DailyFixtureDiscoveryError,
    DiscoveredFixture,
)


TARGET_DATE = date(2026, 12, 27)


def make_fixture(
    fixture_id="101",
    competition="Premier League",
    home_team="Arsenal",
    away_team="Chelsea",
    kickoff="2026-12-27T15:00:00Z",
    status="SCHEDULED",
):
    return {
        "fixture_id": fixture_id,
        "competition": competition,
        "home_team": home_team,
        "away_team": away_team,
        "kickoff": kickoff,
        "status": status,
    }


def test_discovers_fixture_on_target_date():
    engine = DailyFixtureDiscoveryEngine()

    result = engine.analyze(
        [make_fixture()],
        target_date=TARGET_DATE,
    )

    assert result.discovered_count == 1
    assert result.candidate_count == 1
    assert result.excluded_count == 0
    assert result.fixtures[0].fixture_id == "101"
    assert result.status == "COMPLETED"


def test_excludes_fixture_on_different_date():
    engine = DailyFixtureDiscoveryEngine()

    result = engine.analyze(
        [make_fixture(kickoff="2026-12-28T15:00:00Z")],
        target_date=TARGET_DATE,
    )

    assert result.discovered_count == 0
    assert result.excluded_count == 1
    assert result.status == "NO_FIXTURES"


def test_accepts_target_date_as_string():
    engine = DailyFixtureDiscoveryEngine()

    result = engine.analyze(
        [make_fixture()],
        target_date="2026-12-27",
    )

    assert result.target_date == TARGET_DATE
    assert result.discovered_count == 1


def test_accepts_target_date_as_datetime():
    engine = DailyFixtureDiscoveryEngine()

    result = engine.analyze(
        [make_fixture()],
        target_date=datetime(2026, 12, 27, 10, 30),
    )

    assert result.target_date == TARGET_DATE
    assert result.discovered_count == 1


def test_accepts_datetime_kickoff():
    engine = DailyFixtureDiscoveryEngine()

    fixture = make_fixture(
        kickoff=datetime(2026, 12, 27, 15, 0, tzinfo=timezone.utc)
    )

    result = engine.analyze([fixture], target_date=TARGET_DATE)

    assert result.discovered_count == 1
    assert isinstance(result.fixtures[0].kickoff, datetime)


def test_accepts_iso_kickoff_with_z_suffix():
    engine = DailyFixtureDiscoveryEngine()

    result = engine.analyze(
        [make_fixture(kickoff="2026-12-27T15:00:00Z")],
        target_date=TARGET_DATE,
    )

    assert result.discovered_count == 1
    assert result.fixtures[0].kickoff.tzinfo is not None


@pytest.mark.parametrize(
    "status",
    [
        "FINISHED",
        "COMPLETED",
        "CANCELLED",
        "CANCELED",
        "ABANDONED",
        "POSTPONED",
        "SUSPENDED",
        "IN_PLAY",
        "LIVE",
    ],
)
def test_excludes_non_upcoming_statuses(status):
    engine = DailyFixtureDiscoveryEngine()

    result = engine.analyze(
        [make_fixture(status=status)],
        target_date=TARGET_DATE,
    )

    assert result.discovered_count == 0
    assert result.excluded_count == 1


@pytest.mark.parametrize(
    "status",
    ["SCHEDULED", "UPCOMING", "NOT_STARTED"],
)
def test_includes_supported_upcoming_statuses(status):
    engine = DailyFixtureDiscoveryEngine()

    result = engine.analyze(
        [make_fixture(status=status)],
        target_date=TARGET_DATE,
    )

    assert result.discovered_count == 1
    assert result.fixtures[0].status == status


def test_normalizes_status_to_uppercase():
    engine = DailyFixtureDiscoveryEngine()

    result = engine.analyze(
        [make_fixture(status="scheduled")],
        target_date=TARGET_DATE,
    )

    assert result.fixtures[0].status == "SCHEDULED"


def test_unknown_status_is_excluded_by_default():
    engine = DailyFixtureDiscoveryEngine()

    result = engine.analyze(
        [make_fixture(status="HALF_TIME")],
        target_date=TARGET_DATE,
    )

    assert result.discovered_count == 0
    assert result.excluded_count == 1
    assert result.status == "COMPLETED_WITH_WARNINGS"
    assert len(result.warnings) == 1


def test_unknown_status_can_be_included():
    engine = DailyFixtureDiscoveryEngine(include_unknown_statuses=True)

    result = engine.analyze(
        [make_fixture(status="SPECIAL_STATUS")],
        target_date=TARGET_DATE,
    )

    assert result.discovered_count == 1
    assert result.fixtures[0].status == "SPECIAL_STATUS"
    assert result.status == "COMPLETED_WITH_WARNINGS"
    assert result.warnings


def test_filters_allowed_competitions():
    engine = DailyFixtureDiscoveryEngine(
        allowed_competitions={"Premier League"}
    )

    fixtures = [
        make_fixture(fixture_id="1", competition="Premier League"),
        make_fixture(
            fixture_id="2",
            competition="La Liga",
            home_team="Barcelona",
            away_team="Real Madrid",
        ),
    ]

    result = engine.analyze(fixtures, target_date=TARGET_DATE)

    assert result.discovered_count == 1
    assert result.fixtures[0].competition == "Premier League"
    assert result.excluded_count == 1


def test_competition_filter_is_case_insensitive():
    engine = DailyFixtureDiscoveryEngine(
        allowed_competitions={"premier league"}
    )

    result = engine.analyze(
        [make_fixture(competition="Premier League")],
        target_date=TARGET_DATE,
    )

    assert result.discovered_count == 1


def test_identical_duplicate_is_removed():
    engine = DailyFixtureDiscoveryEngine()
    fixture = make_fixture()

    result = engine.analyze(
        [fixture, fixture.copy()],
        target_date=TARGET_DATE,
    )

    assert result.candidate_count == 2
    assert result.discovered_count == 1
    assert result.duplicate_count == 1
    assert result.excluded_count == 1


def test_conflicting_fixture_id_excludes_all_records():
    engine = DailyFixtureDiscoveryEngine()

    fixtures = [
        make_fixture(fixture_id="101", home_team="Arsenal"),
        make_fixture(fixture_id="101", home_team="Liverpool"),
    ]

    result = engine.analyze(fixtures, target_date=TARGET_DATE)

    assert result.candidate_count == 2
    assert result.discovered_count == 0
    assert result.conflict_count == 1
    assert result.excluded_count == 2
    assert result.status == "COMPLETED_WITH_WARNINGS"
    assert result.warnings


def test_different_fixture_ids_are_not_duplicates():
    engine = DailyFixtureDiscoveryEngine()

    fixtures = [
        make_fixture(fixture_id="101"),
        make_fixture(fixture_id="102"),
    ]

    result = engine.analyze(fixtures, target_date=TARGET_DATE)

    assert result.discovered_count == 2
    assert result.duplicate_count == 0
    assert result.conflict_count == 0


def test_sorts_fixtures_by_kickoff():
    engine = DailyFixtureDiscoveryEngine()

    fixtures = [
        make_fixture(
            fixture_id="3",
            home_team="Team C",
            away_team="Team D",
            kickoff="2026-12-27T20:00:00Z",
        ),
        make_fixture(
            fixture_id="1",
            home_team="Team A",
            away_team="Team B",
            kickoff="2026-12-27T12:00:00Z",
        ),
        make_fixture(
            fixture_id="2",
            home_team="Team E",
            away_team="Team F",
            kickoff="2026-12-27T16:00:00Z",
        ),
    ]

    result = engine.analyze(fixtures, target_date=TARGET_DATE)

    assert [item.fixture_id for item in result.fixtures] == [
        "1",
        "2",
        "3",
    ]


def test_sorts_mixed_naive_and_timezone_aware_datetimes():
    engine = DailyFixtureDiscoveryEngine()

    fixtures = [
        make_fixture(
            fixture_id="2",
            kickoff=datetime(2026, 12, 27, 16, 0),
        ),
        make_fixture(
            fixture_id="1",
            kickoff=datetime(2026, 12, 27, 12, 0, tzinfo=timezone.utc),
        ),
    ]

    result = engine.analyze(fixtures, target_date=TARGET_DATE)

    assert [item.fixture_id for item in result.fixtures] == ["1", "2"]


def test_empty_fixture_list():
    engine = DailyFixtureDiscoveryEngine()

    result = engine.analyze([], target_date=TARGET_DATE)

    assert result.candidate_count == 0
    assert result.discovered_count == 0
    assert result.excluded_count == 0
    assert result.status == "NO_FIXTURES"


def test_result_contains_discovered_fixture_dataclass():
    engine = DailyFixtureDiscoveryEngine()

    result = engine.analyze(
        [make_fixture()],
        target_date=TARGET_DATE,
    )

    assert isinstance(result.fixtures[0], DiscoveredFixture)


def test_integer_fixture_id_is_converted_to_string():
    engine = DailyFixtureDiscoveryEngine()

    result = engine.analyze(
        [make_fixture(fixture_id=123)],
        target_date=TARGET_DATE,
    )

    assert result.fixtures[0].fixture_id == "123"


@pytest.mark.parametrize(
    "fixture",
    [
        {
            "competition": "Premier League",
            "home_team": "Arsenal",
            "away_team": "Chelsea",
            "kickoff": "2026-12-27T15:00:00Z",
        },
        make_fixture(fixture_id=""),
        make_fixture(fixture_id=True),
    ],
)
def test_rejects_invalid_fixture_id(fixture):
    engine = DailyFixtureDiscoveryEngine()

    with pytest.raises(DailyFixtureDiscoveryError):
        engine.analyze([fixture], target_date=TARGET_DATE)


@pytest.mark.parametrize(
    "field",
    ["competition", "home_team", "away_team"],
)
def test_rejects_missing_required_text(field):
    engine = DailyFixtureDiscoveryEngine()
    fixture = make_fixture()
    fixture[field] = ""

    with pytest.raises(DailyFixtureDiscoveryError):
        engine.analyze([fixture], target_date=TARGET_DATE)


def test_rejects_same_home_and_away_team():
    engine = DailyFixtureDiscoveryEngine()

    with pytest.raises(DailyFixtureDiscoveryError):
        engine.analyze(
            [make_fixture(home_team="Arsenal", away_team="Arsenal")],
            target_date=TARGET_DATE,
        )


@pytest.mark.parametrize(
    "kickoff",
    [None, 123, "not-a-date"],
)
def test_rejects_invalid_kickoff(kickoff):
    engine = DailyFixtureDiscoveryEngine()

    with pytest.raises(DailyFixtureDiscoveryError):
        engine.analyze(
            [make_fixture(kickoff=kickoff)],
            target_date=TARGET_DATE,
        )


@pytest.mark.parametrize(
    "target_date",
    ["not-a-date", 123, None],
)
def test_rejects_invalid_target_date(target_date):
    engine = DailyFixtureDiscoveryEngine()

    with pytest.raises(DailyFixtureDiscoveryError):
        engine.analyze([], target_date=target_date)


@pytest.mark.parametrize(
    "fixtures",
    [None, {}, "not-a-list", 123],
)
def test_rejects_invalid_fixtures_container(fixtures):
    engine = DailyFixtureDiscoveryEngine()

    with pytest.raises(DailyFixtureDiscoveryError):
        engine.analyze(fixtures, target_date=TARGET_DATE)


def test_rejects_non_set_allowed_competitions():
    with pytest.raises(DailyFixtureDiscoveryError):
        DailyFixtureDiscoveryEngine(
            allowed_competitions=["Premier League"]
        )


def test_rejects_empty_competition_name_in_configuration():
    with pytest.raises(DailyFixtureDiscoveryError):
        DailyFixtureDiscoveryEngine(
            allowed_competitions={"Premier League", ""}
        )


def test_rejects_non_boolean_unknown_status_configuration():
    with pytest.raises(DailyFixtureDiscoveryError):
        DailyFixtureDiscoveryEngine(include_unknown_statuses="yes")


def test_warnings_are_reported_even_when_no_fixtures_are_discovered():
    engine = DailyFixtureDiscoveryEngine()

    result = engine.analyze(
        [make_fixture(status="UNKNOWN_STATUS")],
        target_date=TARGET_DATE,
    )

    assert result.discovered_count == 0
    assert result.status == "COMPLETED_WITH_WARNINGS"
    assert result.warnings
