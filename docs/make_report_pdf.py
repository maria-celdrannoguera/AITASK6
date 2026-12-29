"""Build REPORT_FINAL.pdf from REPORT_FINAL.md using reportlab.

Usage: python make_report_pdf.py
"""

from __future__ import annotations

import html
import re
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image, KeepTogether, PageBreak, Paragraph, Preformatted, SimpleDocTemplate,
    Spacer, Table, TableStyle, XPreformatted,
)
from reportlab.platypus.flowables import HRFlowable

ROOT = Path(__file__).resolve().parent.parent
MD_PATH = ROOT / "REPORT_FINAL.md"
PDF_PATH = ROOT / "REPORT_FINAL.pdf"

# Fonts (Arial Unicode handles Spanish accents + math symbols)
FONT_REG = "/Library/Fonts/Arial Unicode.ttf"
FONT_BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
FONT_ITALIC = "/System/Library/Fonts/Supplemental/Arial Italic.ttf"
HAS_UNICODE = Path(FONT_REG).exists()
if HAS_UNICODE:
    pdfmetrics.registerFont(TTFont("ReportBody", FONT_REG))
    pdfmetrics.registerFont(TTFont("ReportBold", FONT_BOLD))
    pdfmetrics.registerFont(TTFont("ReportItalic", FONT_ITALIC))
    pdfmetrics.registerFontFamily("ReportBody", normal="ReportBody",
                                  bold="ReportBold", italic="ReportItalic",
                                  boldItalic="ReportBold")
    BODY_FONT = "ReportBody"
    BOLD_FONT = "ReportBold"
else:
    BODY_FONT = "Helvetica"
    BOLD_FONT = "Helvetica-Bold"


def esc(text: str) -> str:
    return html.escape(text, quote=False)


def inline(text: str) -> str:
    """Convert basic inline markdown to reportlab XML."""
    text = text.strip()
    # protect inline code
    code_parts = []

    def stash_code(m):
        code_parts.append(esc(m.group(1)))
        return f"\x00CODE{len(code_parts) - 1}\x00"

    text = re.sub(r"`([^`]+)`", stash_code, text)
    # escape remaining text (but keep ** markers)
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"\*(.+?)\*", r"<i>\1</i>", text)

    def restore_code(m):
        return f'<font face="Courier" size="8.5">{code_parts[int(m.group(1))]}</font>'

    text = re.sub(r"\x00CODE(\d+)\x00", restore_code, text)
    return text.replace("\\|", "|")


def split_row(line: str):
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    cells = re.split(r"(?<!\\)\|", line)
    return [c.strip().replace("\\|", "|") for c in cells]


def is_sep_row(line: str) -> bool:
    cells = split_row(line)
    return all(re.fullmatch(r":?-{2,}:?", c.strip()) for c in cells if c.strip() != "")


def build():
    md = MD_PATH.read_text(encoding="utf-8").splitlines()
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleR", parent=styles["Title"], fontName=BOLD_FONT, fontSize=19,
        leading=23, alignment=TA_CENTER, textColor=colors.HexColor("#1F3A5F"),
        spaceAfter=8)
    subtitle_style = ParagraphStyle(
        "SubtitleR", parent=styles["Normal"], fontName=BODY_FONT, fontSize=10.5,
        leading=14, alignment=TA_CENTER, textColor=colors.HexColor("#444444"),
        spaceAfter=3)
    h2_style = ParagraphStyle(
        "H2R", parent=styles["Heading2"], fontName=BOLD_FONT, fontSize=14,
        leading=18, textColor=colors.HexColor("#1F3A5F"), spaceBefore=12, spaceAfter=6)
    h3_style = ParagraphStyle(
        "H3R", parent=styles["Heading3"], fontName=BOLD_FONT, fontSize=11.5,
        leading=15, textColor=colors.HexColor("#2E5C8A"), spaceBefore=9, spaceAfter=4)
    body_style = ParagraphStyle(
        "BodyR", parent=styles["Normal"], fontName=BODY_FONT, fontSize=9.6,
        leading=13.4, alignment=TA_JUSTIFY, spaceAfter=5)
    bullet_style = ParagraphStyle(
        "BulletR", parent=body_style, leftIndent=14, bulletIndent=3,
        spaceAfter=2.5)
    code_style = ParagraphStyle(
        "CodeR", parent=styles["Code"], fontName="Courier", fontSize=7.8,
        leading=9.8, backColor=colors.HexColor("#F2F4F7"),
        borderColor=colors.HexColor("#D5DBE3"), borderWidth=0.5,
        borderPadding=5, leftIndent=2, spaceBefore=3, spaceAfter=7)
    caption_style = ParagraphStyle(
        "CaptionR", parent=body_style, fontName="ReportItalic" if HAS_UNICODE else "Helvetica-Oblique",
        fontSize=8.2, leading=10.5, alignment=TA_CENTER,
        textColor=colors.HexColor("#555555"), spaceBefore=2, spaceAfter=8)
    cell_style = ParagraphStyle(
        "CellR", fontName=BODY_FONT, fontSize=7.9, leading=9.8)
    cell_hdr_style = ParagraphStyle(
        "CellHdrR", fontName=BOLD_FONT, fontSize=7.9, leading=9.8,
        textColor=colors.white)

    story = []
    para_buf = []
    list_buf = []  # (kind, text)
    table_buf = []
    in_code = False
    code_buf = []
    first_h1_done = False

    def flush_para():
        nonlocal para_buf
        if para_buf:
            text = " ".join(x.strip() for x in para_buf).strip()
            if text:
                story.append(Paragraph(inline(text), body_style))
            para_buf = []

    def flush_list():
        nonlocal list_buf
        if not list_buf:
            return
        for kind, text in list_buf:
            if kind == "ul":
                story.append(Paragraph(inline(text), bullet_style, bulletText="•"))
            else:
                num, content = text
                story.append(Paragraph(inline(content), bullet_style, bulletText=f"{num}."))
        list_buf = []

    def make_table(rows):
        ncols = max(len(r) for r in rows)
        rows = [r + [""] * (ncols - len(r)) for r in rows]
        data = []
        for i, row in enumerate(rows):
            st = cell_hdr_style if i == 0 else cell_style
            data.append([Paragraph(inline(c), st) for c in row])
        avail = A4[0] - 3.0 * cm
        # width heuristic: longer text columns get more space, bounded
        weights = []
        for j in range(ncols):
            max_len = max(len(re.sub(r"[*`]", "", r[j])) for r in rows[:min(len(rows), 12)])
            weights.append(max(4.0, min(65.0, max_len)))
        total = sum(weights)
        widths = [max(1.15 * cm, avail * w / total) for w in weights]
        scale = avail / sum(widths)
        widths = [w * scale for w in widths]
        tbl = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
        cmds = [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2E5C8A")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B8C4D2")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 3.5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 3.5),
            ("TOPPADDING", (0, 0), (-1, -1), 2.8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2.8),
        ]
        for i in range(1, len(rows)):
            if i % 2 == 0:
                cmds.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#F3F6FA")))
        tbl.setStyle(TableStyle(cmds))
        # small spacer after table and before following content
        return tbl

    def add_image(path_str, alt):
        p = ROOT / path_str
        if not p.exists():
            story.append(Paragraph(f"[Imagen no encontrada: {esc(path_str)}]", caption_style))
            return
        with PILImage.open(p) as im:
            w, h = im.size
        max_w = A4[0] - 3.0 * cm
        max_h = 9.5 * cm
        width = max_w
        height = width * h / w
        if height > max_h:
            height = max_h
            width = height * w / h
        img = Image(str(p), width=width, height=height)
        story.append(KeepTogether([
            Spacer(1, 3), img,
            Paragraph(inline(alt) if alt else esc(p.name), caption_style)
        ]))

    i = 0
    # Skip markdown header block cleanly: process line by line
    while i < len(md):
        raw = md[i]
        line = raw.rstrip()
        stripped = line.strip()

        if in_code:
            if stripped.startswith("```"):
                in_code = False
                story.append(XPreformatted(esc("\n".join(code_buf)), code_style))
                code_buf = []
            else:
                code_buf.append(raw)
            i += 1
            continue

        if stripped.startswith("```"):
            flush_para(); flush_list(); table_buf = []
            in_code = True
            code_buf = []
            i += 1
            continue

        # table block
        if stripped.startswith("|") and stripped.endswith("|"):
            flush_para(); flush_list()
            if i + 1 < len(md) and is_sep_row(md[i + 1]):
                rows = [split_row(stripped)]
                i += 2
                while i < len(md) and md[i].strip().startswith("|"):
                    rows.append(split_row(md[i]))
                    i += 1
                story.append(Spacer(1, 2))
                story.append(make_table(rows))
                story.append(Spacer(1, 4))
                continue
            else:
                para_buf.append(line)
                i += 1
                continue

        if not stripped:
            flush_para(); flush_list()
            i += 1
            continue

        if stripped.startswith("---") and stripped.strip("-") == "":
            flush_para(); flush_list()
            story.append(HRFlowable(width="100%", thickness=0.7,
                                    color=colors.HexColor("#C8D2DE"),
                                    spaceBefore=4, spaceAfter=7))
            i += 1
            continue

        if stripped.startswith("# "):
            flush_para(); flush_list()
            if not first_h1_done:
                story.append(Spacer(1, 0.8 * cm))
                first_h1_done = True
            story.append(Paragraph(inline(stripped[2:].strip()), title_style))
            i += 1
            continue

        if stripped.startswith("## "):
            flush_para(); flush_list()
            story.append(Paragraph(inline(stripped[3:].strip()), h2_style))
            i += 1
            continue

        if stripped.startswith("### "):
            flush_para(); flush_list()
            story.append(Paragraph(inline(stripped[4:].strip()), h3_style))
            i += 1
            continue

        img_m = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", stripped)
        if img_m:
            flush_para(); flush_list()
            add_image(img_m.group(2).strip(), img_m.group(1).strip())
            i += 1
            continue

        m = re.match(r"^-\s+(.*)", stripped)
        if m:
            flush_para()
            list_buf.append(("ul", m.group(1)))
            i += 1
            continue

        m = re.match(r"^(\d+)\.\s+(.*)", stripped)
        if m:
            flush_para()
            list_buf.append(("ol", (m.group(1), m.group(2))))
            i += 1
            continue

        # continuation/subtitle lines after title (e.g. **Informe...**) handled as paragraphs
        para_buf.append(line)
        i += 1

    flush_para(); flush_list()

    def on_page(canvas, doc):
        canvas.saveState()
        canvas.setFont(BODY_FONT, 8)
        canvas.setFillColor(colors.HexColor("#777777"))
        canvas.drawString(1.5 * cm, 1.0 * cm,
                          "6_AI · Robust Deep Learning Watermarking · Sequential Embedding")
        canvas.drawRightString(A4[0] - 1.5 * cm, 1.0 * cm,
                               f"Página {doc.page}")
        canvas.setStrokeColor(colors.HexColor("#D5DBE3"))
        canvas.setLineWidth(0.4)
        canvas.line(1.5 * cm, 1.25 * cm, A4[0] - 1.5 * cm, 1.25 * cm)
        canvas.restoreState()

    doc = SimpleDocTemplate(
        str(PDF_PATH), pagesize=A4,
        leftMargin=1.5 * cm, rightMargin=1.5 * cm,
        topMargin=1.5 * cm, bottomMargin=1.6 * cm,
        title="6_AI — Robust Deep Learning Watermarking (Informe final)",
        author="Equipo 6_AI",
    )
    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
    print(f"PDF generado: {PDF_PATH}")


if __name__ == "__main__":
    build()
