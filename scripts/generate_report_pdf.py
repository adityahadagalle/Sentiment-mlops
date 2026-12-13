"""Generate professionally formatted PDF version of FINAL_MLOPS_PROJECT_REPORT.md using ReportLab."""

from __future__ import annotations

import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer


def build_pdf(md_path: Path, pdf_path: Path) -> None:
    text = md_path.read_text(encoding="utf-8")
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle", parent=styles["Title"], fontSize=18, leading=22, spaceAfter=12, textColor=colors.HexColor("#0f172a")
    )
    h2_style = ParagraphStyle(
        "Heading2Custom", parent=styles["Heading2"], fontSize=13, leading=16, spaceBefore=12, spaceAfter=6, textColor=colors.HexColor("#1e3a8a")
    )
    body_style = ParagraphStyle(
        "BodyCustom", parent=styles["BodyText"], fontSize=10, leading=14, spaceAfter=5
    )
    code_style = ParagraphStyle(
        "CodeCustom", parent=styles["Code"], fontSize=8.5, leading=11, backColor=colors.HexColor("#f1f5f9"), spaceAfter=6
    )

    story = []
    in_code = False
    code_buf: list[str] = []

    def _clean(s: str) -> str:
        s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
        s = re.sub(r"`(.+?)`", r"<font name='Courier'>\1</font>", s)
        return s

    for line in text.splitlines():
        if line.strip().startswith("```"):
            if in_code:
                story.append(Paragraph("<br/>".join(_clean(c) for c in code_buf), code_style))
                code_buf = []
                in_code = False
            else:
                in_code = True
            continue
        if in_code:
            code_buf.append(line)
            continue

        stripped = line.strip()
        if not stripped or stripped == "---":
            story.append(Spacer(1, 0.08 * inch))
        elif stripped.startswith("# "):
            story.append(Paragraph(_clean(stripped[2:]), title_style))
        elif stripped.startswith("## "):
            story.append(Paragraph(_clean(stripped[3:]), h2_style))
        elif stripped.startswith("### "):
            story.append(Paragraph(f"<b>{_clean(stripped[4:])}</b>", body_style))
        else:
            story.append(Paragraph(_clean(stripped), body_style))

    doc = SimpleDocTemplate(str(pdf_path), pagesize=A4, leftMargin=0.75 * inch, rightMargin=0.75 * inch, topMargin=0.75 * inch, bottomMargin=0.75 * inch)
    doc.build(story)


if __name__ == "__main__":
    build_pdf(Path("reports/FINAL_MLOPS_PROJECT_REPORT.md"), Path("reports/FINAL_MLOPS_PROJECT_REPORT.pdf"))
    print("PDF generated successfully.")
