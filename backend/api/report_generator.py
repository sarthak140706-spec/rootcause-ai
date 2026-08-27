from io import BytesIO
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import (
    ParagraphStyle,
    getSampleStyleSheet,
)
from reportlab.lib.units import mm
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    HRFlowable,
    KeepTogether,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)


# ============================================================
# COLORS
# ============================================================

NAVY = colors.HexColor("#0B1220")
NAVY_LIGHT = colors.HexColor("#172033")
CYAN = colors.HexColor("#06B6D4")
CYAN_LIGHT = colors.HexColor("#CFFAFE")

TEXT = colors.HexColor("#111827")
TEXT_MUTED = colors.HexColor("#64748B")

BORDER = colors.HexColor("#CBD5E1")
LIGHT_BG = colors.HexColor("#F8FAFC")

RED = colors.HexColor("#DC2626")
ORANGE = colors.HexColor("#EA580C")
AMBER = colors.HexColor("#D97706")
GREEN = colors.HexColor("#059669")


# ============================================================
# HELPERS
# ============================================================

def safe_text(value):
    """
    Make text safe for basic ReportLab PDF fonts.

    This intentionally replaces characters that can produce
    broken glyphs in standard Helvetica.
    """

    if value is None:
        return ""

    text = str(value)

    replacements = {
        "ρ": "rho",
        "→": "->",
        "–": "-",
        "—": "-",
        "·": "-",
        "“": '"',
        "”": '"',
        "’": "'",
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    return text


def confidence_percent(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0

    if abs(value) <= 1:
        value *= 100

    return value


def severity_color(severity):
    severity = safe_text(
        severity
    ).lower()

    mapping = {
        "critical": RED,
        "high": ORANGE,
        "medium": AMBER,
        "low": GREEN,
    }

    return mapping.get(
        severity,
        TEXT_MUTED,
    )


def format_datetime(value):
    if not value:
        return "-"

    try:
        parsed = datetime.fromisoformat(
            str(value).replace(
                "Z",
                "+00:00",
            )
        )

        return parsed.strftime(
            "%d %b %Y, %I:%M:%S %p"
        )

    except Exception:
        return safe_text(value)


# ============================================================
# DOCUMENT CLASS
# ============================================================

class RootCauseReportTemplate(
    BaseDocTemplate
):

    def __init__(
        self,
        buffer,
        incident_id,
        **kwargs,
    ):

        super().__init__(
            buffer,
            pagesize=A4,
            rightMargin=18 * mm,
            leftMargin=18 * mm,
            topMargin=24 * mm,
            bottomMargin=18 * mm,
            **kwargs,
        )

        self.incident_id = (
            incident_id
        )

        frame = Frame(
            self.leftMargin,
            self.bottomMargin,
            self.width,
            self.height,
            id="normal",
        )

        template = PageTemplate(
            id="RootCauseReport",
            frames=[frame],
            onPage=self._draw_page,
        )

        self.addPageTemplates(
            [template]
        )

    def _draw_page(
        self,
        canvas,
        doc,
    ):

        canvas.saveState()

        width, height = A4

        # ----------------------------------------------------
        # HEADER
        # ----------------------------------------------------

        canvas.setFillColor(
            NAVY
        )

        canvas.rect(
            0,
            height - 18 * mm,
            width,
            18 * mm,
            stroke=0,
            fill=1,
        )

        canvas.setFillColor(
            colors.white
        )

        canvas.setFont(
            "Helvetica-Bold",
            13,
        )

        canvas.drawString(
            18 * mm,
            height - 11.5 * mm,
            "RootCause AI",
        )

        canvas.setFillColor(
            CYAN
        )

        canvas.setFont(
            "Helvetica-Bold",
            8.5,
        )

        canvas.drawRightString(
            width - 18 * mm,
            height - 11.5 * mm,
            safe_text(
                self.incident_id
            ),
        )

        # ----------------------------------------------------
        # FOOTER
        # ----------------------------------------------------

        canvas.setStrokeColor(
            BORDER
        )

        canvas.line(
            18 * mm,
            12 * mm,
            width - 18 * mm,
            12 * mm,
        )

        canvas.setFillColor(
            TEXT_MUTED
        )

        canvas.setFont(
            "Helvetica",
            7.5,
        )

        canvas.drawString(
            18 * mm,
            7.5 * mm,
            "Generated by RootCause AI Investigation Engine",
        )

        canvas.drawRightString(
            width - 18 * mm,
            7.5 * mm,
            f"Page {doc.page}",
        )

        canvas.restoreState()


# ============================================================
# STYLES
# ============================================================

def build_styles():

    base = (
        getSampleStyleSheet()
    )

    styles = {}

    styles["title"] = (
        ParagraphStyle(
            "ReportTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=22,
            leading=27,
            textColor=NAVY,
            alignment=TA_LEFT,
            spaceAfter=5 * mm,
        )
    )

    styles["subtitle"] = (
        ParagraphStyle(
            "Subtitle",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=9,
            leading=13,
            textColor=TEXT_MUTED,
            spaceAfter=6 * mm,
        )
    )

    styles["section"] = (
        ParagraphStyle(
            "Section",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=13,
            leading=16,
            textColor=NAVY,
            spaceBefore=5 * mm,
            spaceAfter=3 * mm,
        )
    )

    styles["body"] = (
        ParagraphStyle(
            "Body",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=8.7,
            leading=12.5,
            textColor=TEXT,
        )
    )

    styles["small"] = (
        ParagraphStyle(
            "Small",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=7.5,
            leading=10,
            textColor=TEXT_MUTED,
        )
    )

    styles["agent_name"] = (
        ParagraphStyle(
            "AgentName",
            parent=base["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=9.5,
            leading=12,
            textColor=NAVY,
            spaceAfter=1 * mm,
        )
    )

    styles["recommendation"] = (
        ParagraphStyle(
            "Recommendation",
            parent=base["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=9,
            leading=12,
            textColor=TEXT,
        )
    )

    return styles


# ============================================================
# TABLE HELPERS
# ============================================================

def label_value_table(
    rows,
    styles,
):

    formatted = []

    for label, value in rows:

        formatted.append(
            [
                Paragraph(
                    f"<b>{safe_text(label)}</b>",
                    styles["small"],
                ),
                Paragraph(
                    safe_text(value),
                    styles["body"],
                ),
            ]
        )

    table = Table(
        formatted,
        colWidths=[
            42 * mm,
            125 * mm,
        ],
        hAlign="LEFT",
    )

    table.setStyle(
        TableStyle(
            [
                (
                    "BACKGROUND",
                    (0, 0),
                    (0, -1),
                    LIGHT_BG,
                ),
                (
                    "BOX",
                    (0, 0),
                    (-1, -1),
                    0.5,
                    BORDER,
                ),
                (
                    "INNERGRID",
                    (0, 0),
                    (-1, -1),
                    0.25,
                    BORDER,
                ),
                (
                    "VALIGN",
                    (0, 0),
                    (-1, -1),
                    "TOP",
                ),
                (
                    "LEFTPADDING",
                    (0, 0),
                    (-1, -1),
                    7,
                ),
                (
                    "RIGHTPADDING",
                    (0, 0),
                    (-1, -1),
                    7,
                ),
                (
                    "TOPPADDING",
                    (0, 0),
                    (-1, -1),
                    6,
                ),
                (
                    "BOTTOMPADDING",
                    (0, 0),
                    (-1, -1),
                    6,
                ),
            ]
        )
    )

    return table


def data_table(
    headers,
    rows,
    widths,
    styles,
):

    data = [
        [
            Paragraph(
                f"<b>{safe_text(header)}</b>",
                styles["small"],
            )
            for header
            in headers
        ]
    ]

    for row in rows:

        data.append(
            [
                Paragraph(
                    safe_text(value),
                    styles["small"],
                )
                for value
                in row
            ]
        )

    table = Table(
        data,
        colWidths=widths,
        repeatRows=1,
        hAlign="LEFT",
    )

    table.setStyle(
        TableStyle(
            [
                (
                    "BACKGROUND",
                    (0, 0),
                    (-1, 0),
                    NAVY_LIGHT,
                ),
                (
                    "TEXTCOLOR",
                    (0, 0),
                    (-1, 0),
                    colors.white,
                ),
                (
                    "BOX",
                    (0, 0),
                    (-1, -1),
                    0.5,
                    BORDER,
                ),
                (
                    "INNERGRID",
                    (0, 0),
                    (-1, -1),
                    0.25,
                    BORDER,
                ),
                (
                    "VALIGN",
                    (0, 0),
                    (-1, -1),
                    "TOP",
                ),
                (
                    "LEFTPADDING",
                    (0, 0),
                    (-1, -1),
                    5,
                ),
                (
                    "RIGHTPADDING",
                    (0, 0),
                    (-1, -1),
                    5,
                ),
                (
                    "TOPPADDING",
                    (0, 0),
                    (-1, -1),
                    5,
                ),
                (
                    "BOTTOMPADDING",
                    (0, 0),
                    (-1, -1),
                    5,
                ),
            ]
        )
    )

    return table


# ============================================================
# GENERATOR
# ============================================================

def generate_investigation_pdf(
    investigation: dict,
):

    incident_id = safe_text(
        investigation.get(
            "incident_id",
            "RC-UNKNOWN",
        )
    )

    buffer = BytesIO()

    doc = RootCauseReportTemplate(
        buffer,
        incident_id=incident_id,
        title=(
            f"RootCause AI - "
            f"{incident_id}"
        ),
        author="RootCause AI",
        subject=(
            "Industrial root-cause "
            "investigation report"
        ),
    )

    styles = build_styles()

    story = []

    # ========================================================
    # TITLE
    # ========================================================

    story.append(
        Paragraph(
            "Root-Cause Investigation Report",
            styles["title"],
        )
    )

    story.append(
        Paragraph(
            (
                "Autonomous industrial failure investigation, "
                "evidence analysis, explainability and "
                "corrective-action report."
            ),
            styles["subtitle"],
        )
    )

    story.append(
        HRFlowable(
            width="100%",
            thickness=1.2,
            color=CYAN,
            spaceAfter=5 * mm,
        )
    )

    # ========================================================
    # SUMMARY
    # ========================================================

    asset = (
        investigation.get(
            "asset",
            {},
        )
        or {}
    )

    root_cause = (
        investigation.get(
            "root_cause",
            {},
        )
        or {}
    )

    confidence = confidence_percent(
        root_cause.get(
            "confidence",
            0,
        )
    )

    severity = safe_text(
        investigation.get(
            "severity",
            "unknown",
        )
    )

    story.append(
        Paragraph(
            "Investigation Summary",
            styles["section"],
        )
    )

    story.append(
        label_value_table(
            [
                (
                    "Investigation ID",
                    incident_id,
                ),
                (
                    "Asset",
                    asset.get(
                        "name",
                        asset.get(
                            "id",
                            "Unknown",
                        ),
                    ),
                ),
                (
                    "Status",
                    investigation.get(
                        "status",
                        "Unknown",
                    ),
                ),
                (
                    "Severity",
                    severity.upper(),
                ),
                (
                    "Primary Root Cause",
                    root_cause.get(
                        "name",
                        "Unknown",
                    ),
                ),
                (
                    "Root-Cause Confidence",
                    f"{confidence:.2f}%",
                ),
                (
                    "Started",
                    format_datetime(
                        investigation.get(
                            "started_at"
                        )
                    ),
                ),
                (
                    "Completed",
                    format_datetime(
                        investigation.get(
                            "completed_at"
                        )
                    ),
                ),
            ],
            styles,
        )
    )

    story.append(
        Spacer(
            1,
            4 * mm,
        )
    )

    # ========================================================
    # ANOMALY
    # ========================================================

    anomaly = (
        investigation.get(
            "anomaly",
            {},
        )
        or {}
    )

    story.append(
        Paragraph(
            "Detected Anomaly",
            styles["section"],
        )
    )

    story.append(
        label_value_table(
            [
                (
                    "Parameter",
                    anomaly.get(
                        "parameter",
                        "Unknown",
                    ),
                ),
                (
                    "Baseline / Previous Value",
                    anomaly.get(
                        "previous_value",
                        "-",
                    ),
                ),
                (
                    "Current Value",
                    anomaly.get(
                        "current_value",
                        "-",
                    ),
                ),
                (
                    "Anomaly Score",
                    f"{float(anomaly.get('anomaly_score', 0)):.4f}",
                ),
            ],
            styles,
        )
    )

    # ========================================================
    # ALTERNATIVE ROOT CAUSES
    # ========================================================

    alternatives = investigation.get(
        "alternative_causes",
        [],
    )

    if alternatives:

        story.append(
            Paragraph(
                "Alternative Root-Cause Candidates",
                styles["section"],
            )
        )

        alternative_rows = []

        for index, item in enumerate(
            alternatives,
            start=1,
        ):

            alternative_rows.append(
                [
                    index,
                    item.get(
                        "name",
                        "Unknown",
                    ),
                    (
                        f"{confidence_percent(item.get('confidence', 0)):.2f}%"
                    ),
                ]
            )

        story.append(
            data_table(
                [
                    "#",
                    "Candidate",
                    "Confidence",
                ],
                alternative_rows,
                [
                    12 * mm,
                    120 * mm,
                    35 * mm,
                ],
                styles,
            )
        )

    # ========================================================
    # AGENT WORKFLOW
    # ========================================================

    agents = investigation.get(
        "agents",
        [],
    )

    if agents:

        story.append(
            Paragraph(
                "Agentic Investigation Workflow",
                styles["section"],
            )
        )

        for index, agent in enumerate(
            agents,
            start=1,
        ):

            block = []

            block.append(
                Paragraph(
                    (
                        f"Agent {index}: "
                        f"{safe_text(agent.get('name', 'Agent'))}"
                    ),
                    styles["agent_name"],
                )
            )

            block.append(
                Paragraph(
                    (
                        f"<b>Question:</b> "
                        f"{safe_text(agent.get('question', ''))}"
                    ),
                    styles["small"],
                )
            )

            block.append(
                Spacer(
                    1,
                    1.5 * mm,
                )
            )

            block.append(
                Paragraph(
                    (
                        f"<b>Result:</b> "
                        f"{safe_text(agent.get('result', ''))}"
                    ),
                    styles["body"],
                )
            )

            block.append(
                Spacer(
                    1,
                    2.5 * mm,
                )
            )

            story.append(
                KeepTogether(
                    block
                )
            )

    # ========================================================
    # EVIDENCE
    # ========================================================

    evidence = investigation.get(
        "evidence",
        [],
    )

    if evidence:

        story.append(
            Paragraph(
                "Evidence Supporting the Conclusion",
                styles["section"],
            )
        )

        evidence_rows = []

        for index, item in enumerate(
            evidence,
            start=1,
        ):

            importance = (
                float(
                    item.get(
                        "importance",
                        0,
                    )
                )
                * 100
            )

            evidence_rows.append(
                [
                    index,
                    item.get(
                        "type",
                        "evidence",
                    ),
                    item.get(
                        "feature",
                        "Unknown",
                    ),
                    item.get(
                        "description",
                        "",
                    ),
                    f"{importance:.1f}%",
                ]
            )

        story.append(
            data_table(
                [
                    "#",
                    "Type",
                    "Feature",
                    "Evidence",
                    "Relevance",
                ],
                evidence_rows,
                [
                    9 * mm,
                    25 * mm,
                    35 * mm,
                    77 * mm,
                    21 * mm,
                ],
                styles,
            )
        )

    # ========================================================
    # XAI
    # ========================================================

    xai = investigation.get(
        "xai",
        [],
    )

    if xai:

        story.append(
            Paragraph(
                "Explainable AI - Feature Contributions",
                styles["section"],
            )
        )

        xai_rows = []

        for index, item in enumerate(
            xai,
            start=1,
        ):

            xai_rows.append(
                [
                    index,
                    item.get(
                        "feature",
                        "Unknown",
                    ),
                    (
                        f"{float(item.get('contribution', 0)):.2f}%"
                    ),
                ]
            )

        story.append(
            data_table(
                [
                    "#",
                    "Feature",
                    "Contribution",
                ],
                xai_rows,
                [
                    12 * mm,
                    120 * mm,
                    35 * mm,
                ],
                styles,
            )
        )

        story.append(
            Spacer(
                1,
                2.5 * mm,
            )
        )

        story.append(
            Paragraph(
                (
                    "Positive and negative contribution values indicate "
                    "the direction and relative influence of each feature "
                    "within the backend explainability engine."
                ),
                styles["small"],
            )
        )

    # ========================================================
    # RECOMMENDATIONS
    # ========================================================

    recommendations = investigation.get(
        "recommendations",
        [],
    )

    if recommendations:

        story.append(
            Paragraph(
                "Recommended Corrective Actions",
                styles["section"],
            )
        )

        for index, item in enumerate(
            recommendations,
            start=1,
        ):

            priority = safe_text(
                item.get(
                    "priority",
                    "medium",
                )
            )

            action = safe_text(
                item.get(
                    "action",
                    "",
                )
            )

            reason = safe_text(
                item.get(
                    "reason",
                    "",
                )
            )

            impact = safe_text(
                item.get(
                    "expected_impact",
                    "",
                )
            )

            recommendation_table = Table(
                [
                    [
                        Paragraph(
                            (
                                f"<b>{index}. "
                                f"{priority.upper()}</b>"
                            ),
                            styles["small"],
                        ),
                        Paragraph(
                            action,
                            styles["recommendation"],
                        ),
                    ],
                    [
                        "",
                        Paragraph(
                            (
                                f"<b>Reason:</b> "
                                f"{reason}"
                            ),
                            styles["body"],
                        ),
                    ],
                    [
                        "",
                        Paragraph(
                            (
                                f"<b>Expected impact:</b> "
                                f"{impact or '-'}"
                            ),
                            styles["small"],
                        ),
                    ],
                ],
                colWidths=[
                    32 * mm,
                    135 * mm,
                ],
            )

            recommendation_table.setStyle(
                TableStyle(
                    [
                        (
                            "BOX",
                            (0, 0),
                            (-1, -1),
                            0.5,
                            BORDER,
                        ),
                        (
                            "BACKGROUND",
                            (0, 0),
                            (0, -1),
                            LIGHT_BG,
                        ),
                        (
                            "VALIGN",
                            (0, 0),
                            (-1, -1),
                            "TOP",
                        ),
                        (
                            "LEFTPADDING",
                            (0, 0),
                            (-1, -1),
                            6,
                        ),
                        (
                            "RIGHTPADDING",
                            (0, 0),
                            (-1, -1),
                            6,
                        ),
                        (
                            "TOPPADDING",
                            (0, 0),
                            (-1, -1),
                            6,
                        ),
                        (
                            "BOTTOMPADDING",
                            (0, 0),
                            (-1, -1),
                            6,
                        ),
                    ]
                )
            )

            story.append(
                KeepTogether(
                    [
                        recommendation_table,
                        Spacer(
                            1,
                            3 * mm,
                        ),
                    ]
                )
            )

    # ========================================================
    # DISCLAIMER
    # ========================================================

    story.append(
        Spacer(
            1,
            5 * mm,
        )
    )

    story.append(
        HRFlowable(
            width="100%",
            thickness=0.6,
            color=BORDER,
            spaceAfter=3 * mm,
        )
    )

    story.append(
        Paragraph(
            (
                "<b>Engineering note:</b> RootCause AI provides "
                "decision-support output. Low-confidence diagnoses "
                "should be verified using physical inspection and "
                "appropriate engineering procedures before major "
                "corrective action is performed."
            ),
            styles["small"],
        )
    )

    # ========================================================
    # BUILD
    # ========================================================

    doc.build(
        story
    )

    buffer.seek(0)

    return buffer