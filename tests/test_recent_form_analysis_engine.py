
import pandas as pd
import pytest

from python.fixture_analysis.recent_form_analysis_engine import (
    RecentFormAnalysisEngine,
    RecentFormAnalysisError,
    RecentFormResult,
)


@pytest.fixture
def historical_matches():
    return pd.DataFrame([
        {"date": "2026-12-10", "home_team": "Arsenal", "away_team": "Chelsea", "home_goals": 3, "away_goals": 1},
        {"date": "2026-12-05", "home_team": "Liverpool", "away_team": "Arsenal", "home_goals": 1, "away_goals": 2},
        {"date": "2026-11-30", "home_team": "Arsenal", "away_team": "Everton", "home_goals": 0, "away_goals": 0},
        {"date": "2026-11-20", "home_team": "Tottenham", "away_team": "Arsenal", "home_goals": 2, "away_goals": 1},
        {"date": "2026-11-15", "home_team": "Arsenal", "away_team": "Newcastle", "home_goals": 2, "away_goals": 0},
        {"date": "2026-11-01", "home_team": "Chelsea", "away_team": "Arsenal", "home_goals": 0, "away_goals": 1},
        {"date": "2026-10-25", "home_team": "Arsenal", "away_team": "Brighton", "home_goals": 2, "away_goals": 2},
        {"date": "2026-10-18", "home_team": "Manchester City", "away_team": "Arsenal", "home_goals": 3, "away_goals": 0},
        {"date": "2026-10-10", "home_team": "Arsenal", "away_team": "West Ham", "home_goals": 4, "away_goals": 1},
        {"date": "2026-10-01", "home_team": "Aston Villa", "away_team": "Arsenal", "home_goals": 1, "away_goals": 1},
        {"date": "2026-09-20", "home_team": "Arsenal", "away_team": "Fulham", "home_goals": 1, "away_goals": 0},
    ])


def test_imports():
    assert RecentFormAnalysisEngine is not None
    assert RecentFormAnalysisError is not None
    assert RecentFormResult is not None

