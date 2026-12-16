"""BNC Cable Test Report PDF generator (ReportLab + Matplotlib)."""
from __future__ import annotations

import io
import math
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from .suite import TestReportData

_FONTS_READY = False
FONT_REG = "Helvetica"
FONT_BOLD = "Helvetica-Bold"


def _ensure_fonts():
    global _FONTS_READY, FONT_REG, FONT_BOLD
    if _FONTS_READY:
        return
    mpl_ttf = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    candidates = [
        (mpl_ttf / "DejaVuSans.ttf", mpl_ttf / "DejaVuSans-Bold.ttf", "DejaVuSans", "DejaVuSans-Bold"),
        (Path(r"C:\Windows\Fonts\segoeui.ttf"), Path(r"C:\Windows\Fonts\segoeuib.ttf"), "SegoeUI", "SegoeUI-Bold"),
        (Path(r"C:\Windows\Fonts\arial.ttf"), Path(r"C:\Windows\Fonts\arialbd.ttf"), "Arial", "Arial-Bold"),
    ]
    for reg_p, bold_p, reg_n, bold_n in candidates:
        if reg_p.exists() and bold_p.exists():
            try:
                pdfmetrics.registerFont(TTFont(reg_n, str(reg_p)))
                pdfmetrics.registerFont(TTFont(bold_n, str(bold_p)))
                FONT_REG = reg_n
                FONT_BOLD = bold_n
                break
            except Exception:
                pass
    _FONTS_READY = True


def sanitize_filename(text: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", (text or "").strip())
    return s.strip("_") or "CABLE"


def default_report_path(report: TestReportData, reports_dir: Path) -> Path:
    reports_dir.mkdir(parents=True, exist_ok=True)
    raw_sn = (report.serial_number or "").strip()
    ts = report.timestamp.strftime("%Y%m%d_%H%M%S")
    if not raw_sn or raw_sn.lower() in ("not specified", "none", "n/a", "-"):
        return reports_dir / f"BNC_Test_{ts}.pdf"
    sn = sanitize_filename(raw_sn)
    return reports_dir / f"BNC_Test_{sn}_{ts}.pdf"


def _render_charts_png(report: TestReportData) -> bytes:
    """Generates a 4-panel high-resolution summary plot PNG for the report."""
    pd = report.plots_data or {}
    fig, axs = plt.subplots(2, 2, figsize=(11.5, 8.2), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")

    # 1. Frequency Response
    ax = axs[0, 0]
    f50 = pd.get("freq_50") or []
    fhz = pd.get("freq_hz") or []
    if f50:
        ax.semilogx([r[0] for r in f50], [r[2] for r in f50], "o-", lw=1.8, ms=4, color="#1D6FA5", label="50 Ω Gain (dB)")
    if fhz:
        ax.semilogx([r[0] for r in fhz], [r[2] for r in fhz], "s--", lw=1.5, ms=4, color="#D96B27", label="High-Z Gain (dB)")
    ax.axhline(0, color="#888", lw=0.8, ls=":")
    ax.axhline(-3.0, color="#B03A2E", lw=0.8, ls="--", alpha=0.6, label="-3 dB")
    ax.set_title("Broadband Frequency Response", fontsize=10, fontweight="bold")
    ax.set_xlabel("Frequency (Hz)", fontsize=8.5)
    ax.set_ylabel("Gain (dB)", fontsize=8.5)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7.5, loc="best")

    # 2. TDR Step / Edge Reflection
    ax = axs[0, 1]
    s50 = pd.get("step_50")
    shz = pd.get("step_hz")
    if s50:
        t, v = s50
        ax.plot(t * 1e9, v, lw=1.6, color="#1D6FA5", label="50 Ω Step Response")
    if shz:
        t, v = shz
        ax.plot(t * 1e9, v, lw=1.4, color="#D96B27", alpha=0.9, label="High-Z Step Response")
    ax.set_title("Fast Edge & TDR Reflection Profile", fontsize=10, fontweight="bold")
    ax.set_xlabel("Time (ns)", fontsize=8.5)
    ax.set_ylabel("Voltage (V)", fontsize=8.5)
    ax.grid(True, alpha=0.3)
    if s50 or shz:
        ax.legend(fontsize=7.5, loc="best")

    # 3. PRBS Eye Diagram
    ax = axs[1, 0]
    eye = pd.get("eye_5") or pd.get("eye_15") or {}
    ft, fv = eye.get("fold_t"), eye.get("fold_v")
    if ft is not None and fv is not None:
        ax.scatter(ft, fv, s=2.5, alpha=0.35, color="#1F8A70", edgecolors="none")
        eh = eye.get("eye_height_pct", float("nan"))
        ew = eye.get("eye_width_pct", float("nan"))
        ax.set_title(f"PRBS-7 Eye Diagram (H={eh:.1f}%, W={ew:.1f}%)", fontsize=10, fontweight="bold")
    else:
        ax.set_title("PRBS-7 Eye Diagram", fontsize=10, fontweight="bold")
        ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
    ax.set_xlabel("Unit Interval (UI)", fontsize=8.5)
    ax.set_ylabel("Voltage (V)", fontsize=8.5)
    ax.set_xlim(0, 1)
    ax.grid(True, alpha=0.3)

    # 4. Shielding & Noise FFT Spectrum
    ax = axs[1, 1]
    nhz = pd.get("noise_hz") or {}
    n50 = pd.get("noise_50") or {}
    if nhz.get("freqs") is not None and len(nhz["freqs"]) > 2:
        f_hz = nhz["freqs"][1:]
        s_hz = nhz["spec"][1:] * 1000.0
        ax.semilogx(f_hz, s_hz, lw=1.0, color="#8E44AD", alpha=0.85, label="High-Z Noise (mV)")
    if n50.get("freqs") is not None and len(n50["freqs"]) > 2:
        f_50 = n50["freqs"][1:]
        s_50 = n50["spec"][1:] * 1000.0
        ax.semilogx(f_50, s_50, lw=1.0, color="#2E86C1", alpha=0.85, label="50 Ω Noise (mV)")
    ax.set_title("Shielding & Noise FFT Spectrum", fontsize=10, fontweight="bold")
    ax.set_xlabel("Frequency (Hz)", fontsize=8.5)
    ax.set_ylabel("Amplitude (mV)", fontsize=8.5)
    ax.grid(True, which="both", alpha=0.3)
    if nhz or n50:
        ax.legend(fontsize=7.5, loc="best")

    plt.tight_layout(pad=1.6)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=180)
    plt.close(fig)
    return buf.getvalue()


def generate_pdf_report(report: TestReportData, out_path: str | Path) -> Path:
    """Saves the test report as an A4 PDF document."""
    _ensure_fonts()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=14 * mm,
        rightMargin=14 * mm,
        topMargin=14 * mm,
        bottomMargin=14 * mm,
        title=f"BNC Cable Test Report - {report.serial_number}",
    )

    styles = getSampleStyleSheet()
    s_title = ParagraphStyle("BncTitle", parent=styles["Normal"], fontName=FONT_BOLD, fontSize=15, leading=19, textColor=colors.white)
    s_sub = ParagraphStyle("BncSub", parent=styles["Normal"], fontName=FONT_REG, fontSize=9.5, leading=13, textColor=colors.HexColor("#D5E1EF"))
    s_h2 = ParagraphStyle("BncH2", parent=styles["Normal"], fontName=FONT_BOLD, fontSize=11, leading=14, textColor=colors.HexColor("#1B365D"), spaceBefore=8, spaceAfter=4)
    s_body = ParagraphStyle("BncBody", parent=styles["Normal"], fontName=FONT_REG, fontSize=8.8, leading=12.5, textColor=colors.HexColor("#222831"))
    s_cell = ParagraphStyle("BncCell", parent=styles["Normal"], fontName=FONT_REG, fontSize=7.8, leading=10.2, textColor=colors.HexColor("#1E242B"))
    s_cell_b = ParagraphStyle("BncCellB", parent=styles["Normal"], fontName=FONT_BOLD, fontSize=7.8, leading=10.2, textColor=colors.HexColor("#1E242B"))

    story = []
    usable_w = A4[0] - 28 * mm

    # Top Header Banner
    hdr_tbl = Table(
        [[
            Paragraph("BNC COAXIAL CABLE QUALITY TEST REPORT", s_title),
            Paragraph(
                f"<b>Serial No:</b> {report.serial_number or 'Not specified'}<br/>"
                f"<b>Date:</b> {report.timestamp.strftime('%Y-%m-%d %H:%M:%S')}",
                ParagraphStyle("HdrRight", parent=s_sub, alignment=2),
            ),
        ]],
        colWidths=[usable_w * 0.64, usable_w * 0.36],
    )
    hdr_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#1B2A3D")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
        ("LEFTPADDING", (0, 0), (-1, -1), 12),
        ("RIGHTPADDING", (0, 0), (-1, -1), 12),
    ]))
    story.append(hdr_tbl)
    story.append(Spacer(1, 5 * mm))

    # Overall Verdict Box
    verdict_bg = colors.HexColor("#E8F8F0") if report.overall_pass else colors.HexColor("#FDEDEE")
    verdict_bd = colors.HexColor("#2E9E66") if report.overall_pass else colors.HexColor("#D64545")
    verdict_fg = "#166B41" if report.overall_pass else "#9C1D1D"
    verdict_txt = "TEST VERDICT: PASS" if report.overall_pass else "TEST VERDICT: FAIL"
    verdict_tbl = Table(
        [[
            Paragraph(f"<font color='{verdict_fg}'><b>{verdict_txt}</b></font>", ParagraphStyle("V1", fontName=FONT_BOLD, fontSize=13, leading=16)),
            Paragraph(
                f"<b>Passed:</b> {report.passed_count} &nbsp;&nbsp;|&nbsp;&nbsp; "
                f"<b>Failed:</b> {report.failed_count} &nbsp;&nbsp;|&nbsp;&nbsp; "
                f"<b>Info:</b> {report.info_count} &nbsp;&nbsp;|&nbsp;&nbsp; "
                f"<b>Duration:</b> {report.duration_s:.1f} s",
                ParagraphStyle("V2", fontName=FONT_REG, fontSize=9, leading=13, alignment=2, textColor=colors.HexColor("#2C3540")),
            ),
        ]],
        colWidths=[usable_w * 0.48, usable_w * 0.52],
    )
    verdict_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), verdict_bg),
        ("BOX", (0, 0), (-1, -1), 1.5, verdict_bd),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
    ]))
    story.append(verdict_tbl)
    story.append(Spacer(1, 4 * mm))

    # Metadata and Instrument Details Table
    meta_rows = [
        [Paragraph("<b>Serial No</b>", s_cell_b), Paragraph(report.serial_number or "Not specified", s_cell),
         Paragraph("<b>Test Profile</b>", s_cell_b), Paragraph(report.mode_name, s_cell)],
        [Paragraph("<b>Cable Spec</b>", s_cell_b), Paragraph(report.cable_spec, s_cell),
         Paragraph("<b>Signal Path</b>", s_cell_b), Paragraph(f"Generator CH{report.gen_channel} → Oscilloscope CH{report.scope_channel}", s_cell)],
        [Paragraph("<b>Signal Generator</b>", s_cell_b), Paragraph(report.gen_idn or "Rigol DG822", s_cell),
         Paragraph("<b>Oscilloscope</b>", s_cell_b), Paragraph(report.osc_idn or "Rigol DS2302A", s_cell)],
        [Paragraph("<b>Operator</b>", s_cell_b), Paragraph(report.operator or "—", s_cell),
         Paragraph("<b>Notes</b>", s_cell_b), Paragraph(report.notes or "—", s_cell)],
    ]
    meta_tbl = Table(meta_rows, colWidths=[usable_w * 0.17, usable_w * 0.33, usable_w * 0.17, usable_w * 0.33])
    meta_tbl.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9")),
        ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#F1F5F9")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(meta_tbl)

    # Summary Comments
    story.append(Paragraph("Engineering Assessment & Summary", s_h2))
    for line in report.summary_comments:
        story.append(Paragraph(f"• {line}", s_body))
        story.append(Spacer(1, 1.5 * mm))

    # Measured Parameters Table
    story.append(Paragraph("Detailed Measurement Parameters & Status", s_h2))
    tbl_data = [[
        Paragraph("<b>Test Group</b>", s_cell_b),
        Paragraph("<b>Parameter</b>", s_cell_b),
        Paragraph("<b>Measured</b>", s_cell_b),
        Paragraph("<b>Limit</b>", s_cell_b),
        Paragraph("<b>Status</b>", s_cell_b),
        Paragraph("<b>Notes</b>", s_cell_b),
    ]]
    row_styles = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1B2A3D")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]
    # White header text
    tbl_data[0] = [
        Paragraph("<font color='white'><b>Test Group</b></font>", s_cell_b),
        Paragraph("<font color='white'><b>Parameter</b></font>", s_cell_b),
        Paragraph("<font color='white'><b>Measured</b></font>", s_cell_b),
        Paragraph("<font color='white'><b>Limit</b></font>", s_cell_b),
        Paragraph("<font color='white'><b>Status</b></font>", s_cell_b),
        Paragraph("<font color='white'><b>Notes</b></font>", s_cell_b),
    ]

    for idx, m in enumerate(report.metrics, start=1):
        val_u = f"{m.value_text} {m.unit}".strip()
        if m.status == "PASS":
            st_html = "<font color='#166B41'><b>PASS</b></font>"
            st_bg = colors.HexColor("#E8F8F0")
        elif m.status == "FAIL":
            st_html = "<font color='#9C1D1D'><b>FAIL</b></font>"
            st_bg = colors.HexColor("#FDEDEE")
        else:
            st_html = "<font color='#2D5A88'><b>INFO</b></font>"
            st_bg = colors.HexColor("#EEF4FB")
        tbl_data.append([
            Paragraph(m.group, s_cell),
            Paragraph(m.name, s_cell),
            Paragraph(f"<b>{val_u}</b>", s_cell_b),
            Paragraph(m.limit_text, s_cell),
            Paragraph(st_html, ParagraphStyle("St", parent=s_cell_b, alignment=1)),
            Paragraph(m.comment, s_cell),
        ])
        if idx % 2 == 0:
            row_styles.append(("BACKGROUND", (0, idx), (3, idx), colors.HexColor("#F8FAFC")))
            row_styles.append(("BACKGROUND", (5, idx), (5, idx), colors.HexColor("#F8FAFC")))
        row_styles.append(("BACKGROUND", (4, idx), (4, idx), st_bg))

    col_w = [usable_w * 0.17, usable_w * 0.24, usable_w * 0.11, usable_w * 0.13, usable_w * 0.09, usable_w * 0.26]
    param_tbl = Table(tbl_data, colWidths=col_w, repeatRows=1)
    param_tbl.setStyle(TableStyle(row_styles))
    story.append(param_tbl)

    # Charts Page
    story.append(PageBreak())
    story.append(Paragraph("Measurement Plots & Signal Analysis", s_h2))
    chart_png = _render_charts_png(report)
    img_buf = io.BytesIO(chart_png)
    img_w = usable_w
    img_h = usable_w * (8.2 / 11.5)
    story.append(Image(img_buf, width=img_w, height=img_h))

    doc.build(story)
    return out_path
