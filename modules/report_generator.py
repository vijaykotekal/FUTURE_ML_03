"""ReportLab PDF generator for Explainable AI Candidate Decision Reports (Feature 7)."""

from __future__ import annotations

import io
from datetime import datetime, timezone
from typing import Any, Sequence

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def _esc(text: Any) -> str:
    """Escape XML/HTML characters for safe ReportLab Paragraph rendering."""
    s = str(text) if text is not None else "Unavailable"
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def generate_candidate_decision_pdf(
    candidate_code: str,
    display_name: str,
    job_title: str,
    department: str | None,
    resume_filename: str,
    rank: int,
    final_score: float,
    skill_score: float,
    similarity_score: float,
    experience_score: float | None,
    education_score: float | None,
    experience_years: float | None,
    highest_degree: str | None,
    matched_mandatory: Sequence[str],
    missing_mandatory: Sequence[str],
    matched_preferred: Sequence[str],
    missing_preferred: Sequence[str],
    additional_skills: Sequence[str],
    explanation_reasons: Sequence[str],
    evidence_records: Sequence[dict[str, Any]],
    uncertainty_flags: Sequence[dict[str, Any]],
    effective_weights: dict[str, float] | None = None,
    session_code: str | None = None,
) -> bytes:
    """Generate a recruiter-friendly Explainable AI PDF decision-support report."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        title=f"HireSense AI Report - {candidate_code}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "HSTitle", parent=styles["Heading1"], fontSize=18, textColor=colors.HexColor("#0f172a"), spaceAfter=4
    )
    sub_style = ParagraphStyle(
        "HSSub", parent=styles["Normal"], fontSize=9.5, textColor=colors.HexColor("#475569"), spaceAfter=12
    )
    h2_style = ParagraphStyle(
        "HSH2", parent=styles["Heading2"], fontSize=12.5, textColor=colors.HexColor("#1e3a8a"), spaceBefore=12, spaceAfter=6
    )
    body_style = ParagraphStyle(
        "HSBody", parent=styles["Normal"], fontSize=9.5, leading=13, textColor=colors.HexColor("#1e293b")
    )
    note_style = ParagraphStyle(
        "HSNote", parent=styles["Normal"], fontSize=8.5, leading=11.5, textColor=colors.HexColor("#1e40af")
    )

    story: list[Any] = []

    # Header
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    story.append(Paragraph("HireSense AI — Explainable Candidate Screening Report", title_style))
    meta_line = f"Role: <b>{_esc(job_title)}</b>"
    if department:
        meta_line += f" ({_esc(department)})"
    if session_code:
        meta_line += f" | Session: <b>{_esc(session_code)}</b>"
    meta_line += f" | Generated: {_esc(generated_at)}"
    story.append(Paragraph(meta_line, sub_style))

    # Candidate Overview Table
    overview_data = [
        ["Candidate", _esc(display_name), "Candidate ID", _esc(candidate_code)],
        ["Resume File", _esc(resume_filename), "Rank in Session", f"#{rank}"],
        ["Experience", f"{experience_years:g} yr(s)" if experience_years is not None else "Unavailable",
         "Education", _esc(highest_degree or "Unavailable")],
    ]
    overview_tbl = Table(overview_data, colWidths=[1.15 * inch, 2.55 * inch, 1.25 * inch, 2.05 * inch])
    overview_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f1f5f9")),
                ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#f1f5f9")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(overview_tbl)
    story.append(Spacer(1, 10))

    # Weighted Score Breakdown
    story.append(Paragraph("1. Weighted Matching Score Breakdown", h2_style))
    eff = effective_weights or {}
    score_rows = [
        ["Component", "Score", "Effective Weight"],
        ["Overall Matching Score", f"{final_score:.2f} / 100", "100%"],
        ["Skill Match (Mandatory + Preferred)", f"{skill_score:.2f}%", f"{eff.get('skills', 0):.1f}%"],
        ["TF-IDF Text Similarity (wording overlap)", f"{similarity_score:.2f}%", f"{eff.get('similarity', 0):.1f}%"],
        ["Experience Assessment",
         f"{experience_score:.2f}%" if experience_score is not None else "Information unavailable",
         f"{eff.get('experience', 0):.1f}%"],
        ["Education Assessment",
         f"{education_score:.2f}%" if education_score is not None else "Information unavailable",
         f"{eff.get('education', 0):.1f}%"],
    ]
    score_tbl = Table(score_rows, colWidths=[3.4 * inch, 2.0 * inch, 1.6 * inch])
    score_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#eff6ff")),
                ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(score_tbl)

    # Requirements Coverage
    story.append(Paragraph("2. Requirements & Skill Gaps", h2_style))
    story.append(Paragraph(f"<b>Matched Mandatory:</b> {_esc(', '.join(matched_mandatory) or 'None')}", body_style))
    story.append(Paragraph(f"<b>Missing Mandatory:</b> {_esc(', '.join(missing_mandatory) or 'None')}", body_style))
    story.append(Paragraph(f"<b>Matched Preferred:</b> {_esc(', '.join(matched_preferred) or 'None')}", body_style))
    story.append(Paragraph(f"<b>Missing Preferred:</b> {_esc(', '.join(missing_preferred) or 'None')}", body_style))
    story.append(Paragraph(f"<b>Additional Skills Found:</b> {_esc(', '.join(additional_skills[:20]) or 'None')}", body_style))

    # Reasons for Ranking
    story.append(Paragraph("3. Explanation of Ranking", h2_style))
    for reason in explanation_reasons:
        story.append(Paragraph(f"• {_esc(reason)}", body_style))

    # Supporting Evidence Table
    story.append(Paragraph("4. Supporting Resume Evidence", h2_style))
    if evidence_records:
        ev_rows = [["Skill", "Status", "Page", "Supporting Resume Excerpt"]]
        for ev in evidence_records[:15]:
            ev_rows.append([
                Paragraph(_esc(ev.get("skill_name", "")), body_style),
                Paragraph(_esc(ev.get("verification_status", "")), body_style),
                Paragraph(_esc(ev.get("page_number") or "N/A"), body_style),
                Paragraph(_esc((ev.get("evidence_sentence") or "No sentence captured")[:180]), body_style),
            ])
        ev_tbl = Table(ev_rows, colWidths=[1.1 * inch, 1.4 * inch, 0.5 * inch, 4.0 * inch])
        ev_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("PADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(ev_tbl)
    else:
        story.append(Paragraph("No matched requirement evidence records available.", body_style))

    # Uncertainties
    story.append(Paragraph("5. Extraction Uncertainties & Manual Verification Notes", h2_style))
    if uncertainty_flags:
        for uf in uncertainty_flags[:12]:
            story.append(
                Paragraph(
                    f"• <b>{_esc(uf.get('category', ''))} ({_esc(uf.get('label', ''))}):</b> "
                    f"{_esc(uf.get('detail', ''))}",
                    body_style,
                )
            )
    else:
        story.append(Paragraph("No major extraction uncertainties flagged.", body_style))

    # Human Decision Support Disclaimer
    story.append(Spacer(1, 14))
    disc_tbl = Table(
        [[Paragraph(
            "<b>Human Decision-Support Notice:</b> This report is generated strictly to assist human recruiters. "
            "HireSense AI does <b>not</b> automatically select or reject any candidate. Protected personal attributes "
            "are excluded from scoring signals; however, automated text similarity and heuristic extraction have "
            "limitations and should always be paired with structured human evaluation.",
            note_style,
        )]],
        colWidths=[7.0 * inch],
    )
    disc_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#eff6ff")),
                ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#93c5fd")),
                ("PADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(disc_tbl)

    doc.build(story)
    return buf.getvalue()
