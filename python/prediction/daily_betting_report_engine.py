
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any
import json


class DailyBettingReportError(ValueError):
    """Raised when daily betting report inputs are invalid."""


@dataclass
class DailyBettingReportSection:
    name: str
    status: str
    summary: str
    item_count: int = 0
    items: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class DailyBettingReport:
    report_date: str
    generated_at: str
    target_date: str
    overall_status: str
    fixture_count: int
    prediction_count: int
    opportunity_count: int
    accumulator_count: int
    approved_count: int
    rejected_count: int
    sections: list[DailyBettingReportSection]
    warnings: list[str] = field(default_factory=list)
    markdown: str = ""
    json_data: str = ""


class DailyBettingReportEngine:
    """
    Converts existing football intelligence results into a daily report.

    This engine:
        - Does not generate predictions.
        - Does not fetch fixtures or odds.
        - Does not calculate betting probabilities.
        - Does not approve or place bets.
        - Does not assume missing data is valid.

    It presents results supplied by upstream engines.
    """

    def __init__(
        self,
        *,
        include_rejected_opportunities: bool = True,
        include_candidate_details: bool = True,
        maximum_items_per_section: int = 100,
    ) -> None:
        if not isinstance(include_rejected_opportunities, bool):
            raise DailyBettingReportError(
                "include_rejected_opportunities must be boolean."
            )

        if not isinstance(include_candidate_details, bool):
            raise DailyBettingReportError(
                "include_candidate_details must be boolean."
            )

        if (
            isinstance(maximum_items_per_section, bool)
            or not isinstance(maximum_items_per_section, int)
            or maximum_items_per_section < 1
        ):
            raise DailyBettingReportError(
                "maximum_items_per_section must be a positive integer."
            )

        self.include_rejected_opportunities = (
            include_rejected_opportunities
        )
        self.include_candidate_details = include_candidate_details
        self.maximum_items_per_section = maximum_items_per_section

    @staticmethod
    def _field(source: Any, name: str, default: Any = None) -> Any:
        if isinstance(source, dict):
            return source.get(name, default)

        return getattr(source, name, default)

    @staticmethod
    def _text(value: Any, default: str = "UNKNOWN") -> str:
        if value is None:
            return default

        result = str(value).strip()
        return result if result else default

    @staticmethod
    def _count(value: Any, name: str) -> int:
        if isinstance(value, bool):
            raise DailyBettingReportError(
                f"{name} must be a non-negative integer."
            )

        if not isinstance(value, int) or value < 0:
            raise DailyBettingReportError(
                f"{name} must be a non-negative integer."
            )

        return value

    @staticmethod
    def _date_text(value: Any, name: str) -> str:
        if isinstance(value, datetime):
            return value.date().isoformat()

        if isinstance(value, date):
            return value.isoformat()

        if isinstance(value, str):
            try:
                return date.fromisoformat(value).isoformat()
            except ValueError as exc:
                raise DailyBettingReportError(
                    f"{name} must be an ISO date in YYYY-MM-DD format."
                ) from exc

        raise DailyBettingReportError(
            f"{name} must be a date, datetime, or ISO date string."
        )

    @staticmethod
    def _generated_text(value: datetime | None) -> str:
        if value is None:
            value = datetime.now(timezone.utc)

        if not isinstance(value, datetime):
            raise DailyBettingReportError(
                "generated_at must be a datetime."
            )

        if value.tzinfo is None:
            raise DailyBettingReportError(
                "generated_at must include timezone information."
            )

        return value.isoformat()

    def _items(
        self,
        source: Any,
        collection_name: str,
    ) -> list[Any]:
        if source is None:
            return []

        collection = self._field(source, collection_name, [])

        if collection is None:
            return []

        if not isinstance(collection, (list, tuple)):
            raise DailyBettingReportError(
                f"{collection_name} must be a list or tuple."
            )

        return list(collection)

    def _normalise_item(self, item: Any) -> dict[str, Any]:
        fields = (
            "fixture_id",
            "home_team",
            "away_team",
            "market",
            "outcome",
            "decimal_odds",
            "model_probability",
            "probability_edge",
            "expected_value",
            "confidence_score",
            "confidence_level",
            "status",
            "selection_status",
            "screening_status",
            "approved_stake",
            "proposed_stake",
            "combined_odds",
            "joint_probability",
            "decision_type",
            "reasons",
            "warnings",
        )

        result: dict[str, Any] = {}

        for name in fields:
            value = self._field(item, name)

            if value is None:
                continue

            if isinstance(value, (str, int, float, bool)):
                result[name] = value
            elif isinstance(value, (list, tuple)):
                result[name] = [
                    str(entry) for entry in value
                ]
            else:
                result[name] = str(value)

        return result

    def _section(
        self,
        name: str,
        source: Any,
        collection_name: str,
        *,
        summary: str,
        status_field: str = "status",
    ) -> DailyBettingReportSection:
        raw_items = self._items(source, collection_name)

        source_status = self._text(
            self._field(source, status_field),
            "NOT_PROVIDED" if source is None else "UNKNOWN",
        ).upper()

        items = []

        if self.include_candidate_details:
            items = [
                self._normalise_item(item)
                for item in raw_items[
                    : self.maximum_items_per_section
                ]
            ]

        warnings = self._items(source, "warnings")

        return DailyBettingReportSection(
            name=name,
            status=source_status,
            summary=summary,
            item_count=len(raw_items),
            items=items,
            warnings=[
                self._text(item)
                for item in warnings
            ],
        )

    def _opportunity_section(
        self,
        screening_result: Any,
    ) -> DailyBettingReportSection:
        opportunities = self._field(
            screening_result, "opportunities", {}
        )

        if opportunities is None:
            opportunities = {}

        if not isinstance(opportunities, dict):
            raise DailyBettingReportError(
                "Screening opportunities must be a dictionary."
            )

        items = []

        for market, outcomes in opportunities.items():
            if not isinstance(outcomes, dict):
                continue

            for outcome, opportunity in outcomes.items():
                item = self._normalise_item(opportunity)
                item.setdefault("market", str(market))
                item.setdefault("outcome", str(outcome))

                status = self._text(
                    self._field(opportunity, "status"),
                    "UNKNOWN",
                ).upper()

                if (
                    status == "REJECTED"
                    and not self.include_rejected_opportunities
                ):
                    continue

                items.append(item)

        if not self.include_candidate_details:
            items = []

        status = self._text(
            self._field(screening_result, "status"),
            "NOT_PROVIDED" if screening_result is None else "UNKNOWN",
        ).upper()

        return DailyBettingReportSection(
            name="Betting opportunities",
            status=status,
            summary=(
                "Opportunities supplied by the betting screening engine."
            ),
            item_count=sum(
                len(outcomes)
                for outcomes in opportunities.values()
                if isinstance(outcomes, dict)
            ),
            items=items[: self.maximum_items_per_section],
            warnings=[
                self._text(item)
                for item in self._items(
                    screening_result, "warnings"
                )
            ],
        )

    def _final_decision_section(
        self,
        final_result: Any,
    ) -> DailyBettingReportSection:
        decisions = self._items(final_result, "decisions")

        items = [
            self._normalise_item(item)
            for item in decisions[
                : self.maximum_items_per_section
            ]
        ] if self.include_candidate_details else []

        status = self._text(
            self._field(final_result, "status"),
            "NO_BET" if final_result is None else "UNKNOWN",
        ).upper()

        return DailyBettingReportSection(
            name="Final betting decisions",
            status=status,
            summary=(
                "Final recommendations that passed the supplied "
                "decision engine."
            ),
            item_count=len(decisions),
            items=items,
            warnings=[
                self._text(item)
                for item in self._items(final_result, "warnings")
            ],
        )

    @staticmethod
    def _section_markdown(
        section: DailyBettingReportSection,
    ) -> list[str]:
        lines = [
            f"## {section.name}",
            "",
            f"- Status: **{section.status}**",
            f"- Items: **{section.item_count}**",
            f"- Summary: {section.summary}",
            "",
        ]

        if section.items:
            for index, item in enumerate(section.items, start=1):
                lines.append(f"### {index}. {item.get('fixture_id', item.get('decision_type', item.get('market', 'Item')))}")

                for key, value in item.items():
                    if key == "fixture_id":
                        continue

                    lines.append(
                        f"- {key.replace('_', ' ').title()}: {value}"
                    )

                lines.append("")

        if section.warnings:
            lines.extend(["### Warnings", ""])
            lines.extend(
                f"- {warning}"
                for warning in section.warnings
            )
            lines.append("")

        return lines

    def _render_markdown(
        self,
        report_date: str,
        generated_at: str,
        target_date: str,
        overall_status: str,
        fixture_count: int,
        prediction_count: int,
        opportunity_count: int,
        accumulator_count: int,
        approved_count: int,
        rejected_count: int,
        sections: list[DailyBettingReportSection],
        warnings: list[str],
    ) -> str:
        lines = [
            "# Football Prediction Intelligence",
            "",
            "# Daily Betting Intelligence Report",
            "",
            f"- Report date: {report_date}",
            f"- Target fixture date: {target_date}",
            f"- Generated at: {generated_at}",
            f"- Overall status: **{overall_status}**",
            "",
            "## Daily Summary",
            "",
            f"- Fixtures discovered: {fixture_count}",
            f"- Predictions generated: {prediction_count}",
            f"- Betting opportunities: {opportunity_count}",
            f"- Accumulators constructed: {accumulator_count}",
            f"- Approved recommendations: {approved_count}",
            f"- Rejected or excluded recommendations: {rejected_count}",
            "",
        ]

        for section in sections:
            lines.extend(self._section_markdown(section))

        if warnings:
            lines.extend(["## Overall Warnings", ""])
            lines.extend(f"- {warning}" for warning in warnings)
            lines.append("")

        lines.extend([
            "---",
            "",
            "This report is an analytical output, not a guarantee "
            "of betting outcomes.",
            "",
        ])

        return "\n".join(lines)

    def analyze(
        self,
        *,
        target_date: date | datetime | str,
        fixture_result: Any = None,
        orchestration_result: Any = None,
        prediction_result: Any = None,
        screening_result: Any = None,
        accumulator_result: Any = None,
        portfolio_result: Any = None,
        risk_control_result: Any = None,
        final_decision_result: Any = None,
        generated_at: datetime | None = None,
        additional_warnings: list[str] | None = None,
    ) -> DailyBettingReport:
        target_date_text = self._date_text(
            target_date, "target_date"
        )

        generated_text = self._generated_text(generated_at)
        report_date = generated_text[:10]

        if additional_warnings is None:
            additional_warnings = []

        if not isinstance(additional_warnings, list):
            raise DailyBettingReportError(
                "additional_warnings must be a list."
            )

        if any(not isinstance(item, str) for item in additional_warnings):
            raise DailyBettingReportError(
                "Every additional warning must be text."
            )

        sections = []

        fixture_source = (
            fixture_result
            if fixture_result is not None
            else orchestration_result
        )

        sections.append(
            self._section(
                "Fixture discovery and analysis",
                fixture_source,
                "fixtures",
                summary=(
                    "Fixtures discovered or processed by the supplied "
                    "fixture engine."
                ),
            )
        )

        sections.append(
            self._section(
                "Prediction results",
                prediction_result,
                "predictions",
                summary=(
                    "Predictions supplied by the prediction engine."
                ),
            )
        )

        sections.append(
            self._opportunity_section(screening_result)
        )

        sections.append(
            self._section(
                "Accumulator assessments",
                accumulator_result,
                "accumulators",
                summary=(
                    "Accumulator construction and validation results."
                ),
            )
        )

        sections.append(
            self._section(
                "Daily portfolio",
                portfolio_result,
                "selected",
                summary=(
                    "Portfolio selections supplied by the portfolio engine."
                ),
            )
        )

        sections.append(
            self._section(
                "Daily risk control",
                risk_control_result,
                "selections",
                summary=(
                    "Stake approvals and restrictions supplied by "
                    "the risk-control engine."
                ),
            )
        )

        sections.append(
            self._final_decision_section(final_decision_result)
        )

        fixture_count = self._count(
            self._field(
                fixture_source,
                "fixture_count",
                self._field(fixture_source, "candidate_count", 0),
            ),
            "fixture_count",
        )

        if fixture_count == 0:
            fixture_count = self._count(
                self._field(fixture_source, "discovered_count", 0),
                "discovered_count",
            )

        prediction_count = self._count(
            self._field(
                prediction_result,
                "prediction_count",
                self._field(prediction_result, "fixture_count", 0),
            ),
            "prediction_count",
        )

        if prediction_count == 0:
            prediction_count = self._count(
                self._field(prediction_result, "candidate_count", 0),
                "candidate_count",
            )

        opportunity_count = self._count(
            self._field(
                screening_result, "candidate_count",
                self._field(screening_result, "qualified_count", 0),
            ),
            "opportunity_count",
        )

        if opportunity_count == 0:
            opportunities = self._field(
                screening_result, "opportunities", {}
            )
            if isinstance(opportunities, dict):
                opportunity_count = sum(
                    len(value)
                    for value in opportunities.values()
                    if isinstance(value, dict)
                )

        accumulator_count = self._count(
            self._field(
                accumulator_result,
                "valid_count",
                self._field(accumulator_result, "candidate_count", 0),
            ),
            "accumulator_count",
        )

        approved_count = self._count(
            self._field(
                final_decision_result, "approved_count", 0
            ),
            "approved_count",
        )

        rejected_count = self._count(
            self._field(
                final_decision_result, "rejected_count", 0
            ),
            "rejected_count",
        )

        final_status = self._text(
            self._field(final_decision_result, "status"),
            "NO_BET" if final_decision_result is None else "UNKNOWN",
        ).upper()

        overall_status = (
            "APPROVED"
            if approved_count > 0
            and final_status in {
                "APPROVED",
                "APPROVED_WITH_EXCLUSIONS",
            }
            else "NO_BET"
            if final_status == "NO_BET"
            else "REVIEW_REQUIRED"
        )

        warnings = list(additional_warnings)

        for section in sections:
            warnings.extend(section.warnings)

        if fixture_source is None:
            warnings.append("Fixture discovery result was not supplied.")

        if prediction_result is None:
            warnings.append("Prediction result was not supplied.")

        if screening_result is None:
            warnings.append("Betting screening result was not supplied.")

        if final_decision_result is None:
            warnings.append("Final betting decision result was not supplied.")

        markdown = self._render_markdown(
            report_date=report_date,
            generated_at=generated_text,
            target_date=target_date_text,
            overall_status=overall_status,
            fixture_count=fixture_count,
            prediction_count=prediction_count,
            opportunity_count=opportunity_count,
            accumulator_count=accumulator_count,
            approved_count=approved_count,
            rejected_count=rejected_count,
            sections=sections,
            warnings=warnings,
        )

        report = DailyBettingReport(
            report_date=report_date,
            generated_at=generated_text,
            target_date=target_date_text,
            overall_status=overall_status,
            fixture_count=fixture_count,
            prediction_count=prediction_count,
            opportunity_count=opportunity_count,
            accumulator_count=accumulator_count,
            approved_count=approved_count,
            rejected_count=rejected_count,
            sections=sections,
            warnings=warnings,
            markdown=markdown,
        )

        report.json_data = json.dumps(
            {
                "report_date": report.report_date,
                "generated_at": report.generated_at,
                "target_date": report.target_date,
                "overall_status": report.overall_status,
                "fixture_count": report.fixture_count,
                "prediction_count": report.prediction_count,
                "opportunity_count": report.opportunity_count,
                "accumulator_count": report.accumulator_count,
                "approved_count": report.approved_count,
                "rejected_count": report.rejected_count,
                "sections": [
                    {
                        "name": section.name,
                        "status": section.status,
                        "summary": section.summary,
                        "item_count": section.item_count,
                        "items": section.items,
                        "warnings": section.warnings,
                    }
                    for section in report.sections
                ],
                "warnings": report.warnings,
            },
            indent=2,
            sort_keys=True,
        )

        return report
