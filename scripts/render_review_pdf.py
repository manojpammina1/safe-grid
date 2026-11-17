"""Render the review manuscript with the bundled Python/reportlab runtime."""

from __future__ import annotations

import html
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "reports/review_20261116"
FONTS = Path("C:/Windows/Fonts")


def inline(text):
    text = html.escape(text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<link href="\2" color="#174e73">\1</link>', text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"`([^`]+)`", r"<font name='Courier'>\1</font>", text)
    return text


def main():
    for name, filename in [
        ("ReviewSerif", "times.ttf"),
        ("ReviewBold", "timesbd.ttf"),
        ("ReviewItalic", "timesi.ttf"),
    ]:
        pdfmetrics.registerFont(TTFont(name, str(FONTS / filename)))
    pdfmetrics.registerFontFamily(
        "ReviewSerif",
        normal="ReviewSerif",
        bold="ReviewBold",
        italic="ReviewItalic",
        boldItalic="ReviewBold",
    )
    body = ParagraphStyle(
        "ResearchBody", fontName="ReviewSerif", fontSize=10.5, leading=13.3, spaceAfter=6
    )
    heading = ParagraphStyle(
        "ResearchHeading",
        parent=body,
        fontName="ReviewBold",
        fontSize=13,
        leading=16,
        spaceBefore=10,
        spaceAfter=7,
        keepWithNext=True,
        textColor=colors.black,
    )
    title = ParagraphStyle(
        "ResearchTitle", parent=heading, fontSize=17, leading=20, alignment=TA_CENTER, spaceAfter=12
    )
    caption = ParagraphStyle(
        "ResearchCaption",
        parent=body,
        fontName="ReviewBold",
        fontSize=9,
        leading=11,
        spaceBefore=8,
        keepWithNext=True,
    )
    cell = ParagraphStyle("ResearchCell", parent=body, fontSize=8, leading=10, spaceAfter=0)
    headcell = ParagraphStyle("ResearchHeadCell", parent=cell, fontName="ReviewBold")
    refstyle = ParagraphStyle(
        "ResearchReference", parent=body, fontSize=9, leading=11.5, spaceAfter=7
    )
    width = letter[0] - 1.3 * inch
    story = []
    lines = (DIR / "PAPER_B.md").read_text(encoding="utf-8").splitlines()
    i = 0
    in_references = False
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line.startswith("# "):
            story.append(Paragraph(inline(line[2:]), title))
            i += 1
            continue
        if line.startswith("## "):
            text = line[3:]
            in_references = text == "References"
            if in_references:
                story.append(PageBreak())
            story.append(Paragraph(inline(text), heading))
            i += 1
            continue
        if line.startswith("| "):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?", c.replace(" ", "")) for c in cells):
                    rows.append(cells)
                i += 1
            n = len(rows[0])
            data = [
                [
                    Paragraph(
                        inline(x.replace("_", " ") if j == 0 else x), headcell if j == 0 else cell
                    )
                    for x in row
                ]
                for j, row in enumerate(rows)
            ]
            table = Table(data, colWidths=[width / n] * n, repeatRows=1, hAlign="LEFT")
            table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eeeeee")),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("LINEABOVE", (0, 0), (-1, 0), 0.6, colors.black),
                        ("LINEBELOW", (0, 0), (-1, 0), 0.4, colors.black),
                        ("LINEBELOW", (0, -1), (-1, -1), 0.6, colors.black),
                        ("LEFTPADDING", (0, 0), (-1, -1), 3),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                        ("TOPPADDING", (0, 0), (-1, -1), 4),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ]
                )
            )
            story.append(table)
            story.append(Spacer(1, 8))
            continue
        image = re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)", line)
        if image:
            label, path = image.groups()
            item = Image(str((DIR / path).resolve()))
            ratio = min(width / item.imageWidth, 6.2 * inch / item.imageHeight)
            item.drawWidth, item.drawHeight = item.imageWidth * ratio, item.imageHeight * ratio
            story.append(
                KeepTogether([Spacer(1, 8), item, Paragraph(inline(label), caption), Spacer(1, 8)])
            )
            i += 1
            continue
        para = [line]
        i += 1
        while (
            i < len(lines) and lines[i].strip() and not lines[i].startswith(("#", "|", "![", "- "))
        ):
            para.append(lines[i].strip())
            i += 1
        text = " ".join(para)
        if text.startswith("Table "):
            story.append(Paragraph(inline(text), caption))
        else:
            story.append(
                Paragraph(
                    inline(text[2:] if text.startswith("- ") else text),
                    refstyle if in_references else body,
                )
            )
    output = DIR / "PAPER_B_REVIEW.pdf"

    def footer(canvas, doc):
        canvas.setFont("ReviewSerif", 8)
        canvas.drawCentredString(letter[0] / 2, 0.35 * inch, str(doc.page))

    SimpleDocTemplate(
        str(output),
        pagesize=letter,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
        title=(
            "Input timing and cold start transfer in day ahead balancing authority load forecasting"
        ),
        author="Sai Kalyani Rachapalli; Siddhartha Patnala; Manoj Pammina",
    ).build(story, onFirstPage=footer, onLaterPages=footer)
    print(output)


if __name__ == "__main__":
    main()
