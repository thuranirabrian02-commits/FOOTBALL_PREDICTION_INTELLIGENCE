
from datetime import datetime, timedelta, timezone

import pytest

from python.fixture_analysis.data_freshness_monitoring_engine import (
    DataFreshnessMonitoringEngine,
    DataFreshnessMonitoringError,
    DataFreshnessRecord,
)


AS_OF = datetime(2026, 12, 27, 12, 0, tzinfo=timezone.utc)


def make_record(
    source_name="FBS",
    data_type="BOOKMAKER_ODDS",
    last_updated="2026-12-27T11:55:00Z",
    max_age_minutes=15,
    required=True,
):
    return {
        "source_name": source_name,
        "data_type": data_type,
        "last_updated": last_updated,
        "max_age_minutes": max_age_minutes,
        "required": required,
    }


def test_fresh_source_is_usable():
    engine = DataFreshnessMonitoringEngine()

    result = engine.analyze(
        [make_record()],
        as_of=AS_OF,
    )

    assert result.source_count == 1
    assert result.fresh_count == 1
    assert result.usable_source_count == 1
    assert result.sources[0].status == "FRESH"
    assert result.sources[0].usable is True
    assert result.status == "READY"
    assert result.ready_for_analysis is True


def test_stale_source_is_not_usable():
    engine = DataFreshnessMonitoringEngine()

    result = engine.analyze(
        [
            make_record(
                last_updated="2026-12-27T11:00:00Z",
                max_age_minutes=15,
            )
        ],
        as_of=AS_OF,
    )

    assert result.stale_count == 1
    assert result.sources[0].status == "STALE"
    assert result.sources[0].usable is False
    assert result.status == "BLOCKED"
    assert result.ready_for_analysis is False


def test_optional_stale_source_generates_warning_without_blocking():
    engine = DataFreshnessMonitoringEngine()

    result = engine.analyze(
        [
            make_record(
                last_updated="2026-12-27T10:00:00Z",
                max_age_minutes=15,
                required=False,
            )
        ],
        as_of=AS_OF,
    )

    assert result.stale_count == 1
    assert result.unusable_required_count == 0
    assert result.status == "READY_WITH_WARNINGS"
    assert result.ready_for_analysis is True
    assert result.warnings


def test_missing_required_timestamp_blocks_analysis():
    engine = DataFreshnessMonitoringEngine()

    result = engine.analyze(
        [make_record(last_updated=None)],
        as_of=AS_OF,
    )

    assert result.missing_timestamp_count == 1
    assert result.unusable_required_count == 1
    assert result.sources[0].status == "MISSING_TIMESTAMP"
    assert result.status == "BLOCKED"
    assert result.ready_for_analysis is False


def test_missing_optional_timestamp_does_not_block_analysis():
    engine = DataFreshnessMonitoringEngine()

    result = engine.analyze(
        [make_record(last_updated=None, required=False)],
        as_of=AS_OF,
    )

    assert result.missing_timestamp_count == 1
    assert result.unusable_required_count == 0
    assert result.status == "READY_WITH_WARNINGS"
    assert result.ready_for_analysis is True


def test_invalid_timestamp_is_reported():
    engine = DataFreshnessMonitoringEngine()

    result = engine.analyze(
        [make_record(last_updated="not-a-timestamp")],
        as_of=AS_OF,
    )

    assert result.invalid_timestamp_count == 1
    assert result.sources[0].status == "INVALID_TIMESTAMP"
    assert result.sources[0].usable is False
    assert result.status == "BLOCKED"


def test_future_timestamp_is_invalid():
    engine = DataFreshnessMonitoringEngine()

    result = engine.analyze(
        [
            make_record(
                last_updated="2026-12-27T13:00:00Z",
            )
        ],
        as_of=AS_OF,
    )

    assert result.invalid_timestamp_count == 1
    assert result.sources[0].status == "INVALID_TIMESTAMP"
    assert result.status == "BLOCKED"


def test_timestamp_one_second_in_future_is_tolerated():
    engine = DataFreshnessMonitoringEngine()

    result = engine.analyze(
        [
            make_record(
                last_updated="2026-12-27T12:00:01Z",
            )
        ],
        as_of=AS_OF,
    )

    assert result.fresh_count == 1
    assert result.sources[0].age_minutes == 0
    assert result.status == "READY"


def test_exact_freshness_limit_is_accepted():
    engine = DataFreshnessMonitoringEngine()

    result = engine.analyze(
        [
            make_record(
                last_updated="2026-12-27T11:45:00Z",
                max_age_minutes=15,
            )
        ],
        as_of=AS_OF,
    )

    assert result.fresh_count == 1
    assert result.sources[0].age_minutes == 15
    assert result.status == "READY"


def test_timestamp_just_beyond_limit_is_stale():
    engine = DataFreshnessMonitoringEngine()

    result = engine.analyze(
        [
            make_record(
                last_updated="2026-12-27T11:44:59Z",
                max_age_minutes=15,
            )
        ],
        as_of=AS_OF,
    )

    assert result.stale_count == 1
    assert result.sources[0].status == "STALE"


def test_calculates_age_in_minutes():
    engine = DataFreshnessMonitoringEngine()

    result = engine.analyze(
        [
            make_record(
                last_updated="2026-12-27T11:30:00Z",
                max_age_minutes=60,
            )
        ],
        as_of=AS_OF,
    )

    assert result.sources[0].age_minutes == 30


def test_accepts_naive_datetime_as_utc():
    engine = DataFreshnessMonitoringEngine()

    result = engine.analyze(
        [
            make_record(
                last_updated=datetime(2026, 12, 27, 11, 30),
                max_age_minutes=60,
            )
        ],
        as_of=datetime(2026, 12, 27, 12, 0),
    )

    assert result.fresh_count == 1
    assert result.sources[0].age_minutes == 30


def test_accepts_timezone_offset_timestamp():
    engine = DataFreshnessMonitoringEngine()

    result = engine.analyze(
        [
            make_record(
                last_updated="2026-12-27T14:00:00+02:00",
                max_age_minutes=15,
            )
        ],
        as_of=AS_OF,
    )

    assert result.fresh_count == 1
    assert result.sources[0].age_minutes == 0


def test_accepts_datetime_as_of_string():
    engine = DataFreshnessMonitoringEngine()

    result = engine.analyze(
        [make_record()],
        as_of="2026-12-27T12:00:00Z",
    )

    assert result.status == "READY"


def test_multiple_sources_are_assessed_independently():
    engine = DataFreshnessMonitoringEngine()

    records = [
        make_record(
            source_name="Historical Database",
            data_type="HISTORICAL_MATCHES",
            last_updated="2026-12-27T10:00:00Z",
            max_age_minutes=1440,
        ),
        make_record(
            source_name="Fixture Provider",
            data_type="FIXTURES",
            last_updated="2026-12-27T11:55:00Z",
            max_age_minutes=60,
        ),
        make_record(
            source_name="Bookmaker",
            data_type="ODDS",
            last_updated="2026-12-27T11:00:00Z",
            max_age_minutes=5,
        ),
    ]

    result = engine.analyze(records, as_of=AS_OF)

    assert result.source_count == 3
    assert result.fresh_count == 2
    assert result.stale_count == 1
    assert result.status == "BLOCKED"


def test_optional_stale_source_does_not_override_required_stale_source():
    engine = DataFreshnessMonitoringEngine()

    records = [
        make_record(
            source_name="Required Source",
            last_updated="2026-12-27T10:00:00Z",
            required=True,
        ),
        make_record(
            source_name="Optional Source",
            last_updated=None,
            required=False,
        ),
    ]

    result = engine.analyze(records, as_of=AS_OF)

    assert result.status == "BLOCKED"
    assert result.unusable_required_count == 1
    assert result.stale_count == 1
    assert result.missing_timestamp_count == 1


def test_empty_records_returns_no_data():
    engine = DataFreshnessMonitoringEngine()

    result = engine.analyze([], as_of=AS_OF)

    assert result.source_count == 0
    assert result.status == "NO_DATA"
    assert result.ready_for_analysis is False
    assert result.warnings


def test_accepts_dataclass_record():
    engine = DataFreshnessMonitoringEngine()

    record = DataFreshnessRecord(
        source_name="Historical Database",
        data_type="HISTORICAL_MATCHES",
        last_updated=AS_OF - timedelta(minutes=5),
        max_age_minutes=60,
    )

    result = engine.analyze([record], as_of=AS_OF)

    assert result.fresh_count == 1
    assert result.sources[0].source_name == "Historical Database"


def test_result_preserves_source_information():
    engine = DataFreshnessMonitoringEngine()

    result = engine.analyze(
        [
            make_record(
                source_name="Odds Provider",
                data_type="PREMATCH_ODDS",
            )
        ],
        as_of=AS_OF,
    )

    source = result.sources[0]

    assert source.source_name == "Odds Provider"
    assert source.data_type == "PREMATCH_ODDS"
    assert source.required is True
    assert source.max_age_minutes == 15


@pytest.mark.parametrize(
    "field,value",
    [
        ("source_name", ""),
        ("source_name", None),
        ("data_type", ""),
        ("data_type", None),
    ],
)
def test_rejects_invalid_source_text(field, value):
    engine = DataFreshnessMonitoringEngine()
    record = make_record()
    record[field] = value

    with pytest.raises(DataFreshnessMonitoringError):
        engine.analyze([record], as_of=AS_OF)


@pytest.mark.parametrize(
    "max_age",
    [0, -1, None, "15", float("inf"), float("nan"), True],
)
def test_rejects_invalid_maximum_age(max_age):
    engine = DataFreshnessMonitoringEngine()

    with pytest.raises(DataFreshnessMonitoringError):
        engine.analyze(
            [make_record(max_age_minutes=max_age)],
            as_of=AS_OF,
        )


@pytest.mark.parametrize(
    "required",
    ["yes", 1, 0, None],
)
def test_rejects_invalid_required_value(required):
    engine = DataFreshnessMonitoringEngine()
    record = make_record(required=required)

    if required is None:
        # None is treated as the default True for dictionary records.
        result = engine.analyze([record], as_of=AS_OF)
        assert result.sources[0].required is True
    else:
        with pytest.raises(DataFreshnessMonitoringError):
            engine.analyze([record], as_of=AS_OF)


@pytest.mark.parametrize(
    "as_of",
    ["not-a-date", "", 123, None],
)
def test_rejects_invalid_as_of(as_of):
    engine = DataFreshnessMonitoringEngine()

    with pytest.raises(DataFreshnessMonitoringError):
        engine.analyze([make_record()], as_of=as_of)


@pytest.mark.parametrize(
    "records",
    [None, {}, "invalid", 123],
)
def test_rejects_invalid_records_container(records):
    engine = DataFreshnessMonitoringEngine()

    with pytest.raises(DataFreshnessMonitoringError):
        engine.analyze(records, as_of=AS_OF)


def test_rejects_invalid_record_type():
    engine = DataFreshnessMonitoringEngine()

    with pytest.raises(DataFreshnessMonitoringError):
        engine.analyze([123], as_of=AS_OF)


def test_source_order_is_preserved():
    engine = DataFreshnessMonitoringEngine()

    records = [
        make_record(source_name="Source B"),
        make_record(source_name="Source A"),
    ]

    result = engine.analyze(records, as_of=AS_OF)

    assert [source.source_name for source in result.sources] == [
        "Source B",
        "Source A",
    ]


def test_all_required_sources_must_be_usable():
    engine = DataFreshnessMonitoringEngine()

    records = [
        make_record(source_name="Source A"),
        make_record(
            source_name="Source B",
            last_updated=None,
        ),
        make_record(
            source_name="Source C",
            last_updated="2026-12-27T11:59:00Z",
        ),
    ]

    result = engine.analyze(records, as_of=AS_OF)

    assert result.required_source_count == 3
    assert result.unusable_required_count == 1
    assert result.usable_source_count == 2
    assert result.ready_for_analysis is False
    assert result.status == "BLOCKED"
