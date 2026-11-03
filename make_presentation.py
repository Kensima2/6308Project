#!/usr/bin/env python3
"""Build report/presentation.pptx, the 15-slide defense deck.

Clean layout: white background, one title, a thin rule, then a table or
figure plus body text. No cards, panels, colour blocks, or drop shadows.

Four sections:
  1 Source data (protocol, EDA, label noise)
  2 Regression model (why LR, the fit, imbalance, calibration, interpretation)
  3 Retention cost model (gain matrix, holdout policy, scenarios, save rate)
  4 Integration (the join, final numbers, caveat) + references/Q&A

Usage: python make_presentation.py   (needs: pip install python-pptx)
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).parent
FIG = ROOT / "artifacts" / "figures"
OUT = ROOT / "report" / "presentation.pptx"

INK = RGBColor(0x1A, 0x1A, 0x1A)
GRAY = RGBColor(0x6B, 0x72, 0x80)
LIGHT = RGBColor(0x9C, 0xA3, 0xAF)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
RULE = RGBColor(0xD1, 0xD5, 0xDB)
RULE_DARK = RGBColor(0x37, 0x41, 0x51)

SW, SH = Inches(13.333), Inches(7.5)
MX = 0.62

PARTS = {1: "1 · Source data",
         2: "2 · Regression model",
         3: "3 · Retention cost model",
         4: "4 · Integration"}

prs = Presentation()
prs.slide_width, prs.slide_height = SW, SH
BLANK = prs.slide_layouts[6]
PAGE = 0


def new_slide():
    global PAGE
    PAGE += 1
    s = prs.slides.add_slide(BLANK)
    bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SW, SH)
    bg.fill.solid()
    bg.fill.fore_color.rgb = WHITE
    bg.line.fill.background()
    bg.shadow.inherit = False
    return s


def text(s, x, y, w, h, runs, size=17, color=INK, bold=False,
         align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, line_spacing=1.0):
    box = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    p = tf.paragraphs[0]
    p.alignment = align
    if isinstance(runs, str):
        runs = [(runs, {})]
    for txt, ov in runs:
        r = p.add_run()
        r.text = txt
        f = r.font
        f.size = Pt(ov.get("size", size))
        f.bold = ov.get("bold", bold)
        f.name = "Calibri"
        f.color.rgb = ov.get("color", color)
    p.line_spacing = line_spacing
    return box


def rule(s, y):
    line = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(MX), Inches(y),
                              Inches(SW.inches - 2 * MX), Inches(0.012))
    line.fill.solid()
    line.fill.fore_color.rgb = RULE
    line.line.fill.background()
    line.shadow.inherit = False


def header(s, part, title):
    text(s, MX, 0.34, SW.inches - 2 * MX, 0.30, PARTS[part].upper(),
         size=11, color=GRAY)
    text(s, MX, 0.64, SW.inches - 2 * MX, 0.72, title, size=28,
         color=INK, bold=True)
    rule(s, 1.44)


def footer_label(s, label):
    text(s, MX, 7.12, 7.5, 0.3, label, size=9.5, color=LIGHT)
    text(s, SW.inches - MX - 1.2, 7.12, 1.2, 0.3, str(PAGE), size=9.5,
         color=LIGHT, align=PP_ALIGN.RIGHT)


def footer(s, part):
    footer_label(s, PARTS[part])


def bullets(s, items, x, y, w, h, size=16, gap=10):
    box = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    first = True
    for level, lead, rest in items:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_after = Pt(gap)
        p.level = level
        bullet = "\u2022  " if level == 0 else "-  "
        r = p.add_run()
        r.text = bullet + lead
        r.font.size = Pt(size)
        r.font.bold = True
        r.font.name = "Calibri"
        r.font.color.rgb = INK
        if rest:
            r2 = p.add_run()
            r2.text = rest
            r2.font.size = Pt(size)
            r2.font.bold = False
            r2.font.name = "Calibri"
            r2.font.color.rgb = INK
    return box


def numbered(s, items, x, y, w, h, size=17, gap=12):
    box = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items, 1):
        p = tf.paragraphs[0] if i == 1 else tf.add_paragraph()
        p.space_after = Pt(gap)
        r = p.add_run()
        r.text = f"{i}.  {item}"
        r.font.size = Pt(size)
        r.font.name = "Calibri"
        r.font.color.rgb = INK


def picture(s, name, x, y, max_w, max_h, caption=None):
    pic = s.shapes.add_picture(str(FIG / name), Inches(x), Inches(y),
                               width=Inches(max_w))
    if pic.height > Inches(max_h):
        ratio = Inches(max_h) / pic.height
        pic.height = int(pic.height * ratio)
        pic.width = int(pic.width * ratio)
    pic.left = int(Inches(x) + (Inches(max_w) - pic.width) / 2)
    pic.top = int(Inches(y) + (Inches(max_h) - pic.height) / 2)
    if caption:
        cap_y = pic.top / 914400 + pic.height / 914400 + 0.06
        text(s, x, cap_y, max_w, 0.50, caption, size=10,
             color=LIGHT, align=PP_ALIGN.CENTER)
    return pic


def add_table(s, rows, x, y, w, col_w=None, font=13, row_h=0.36,
              bold_cells=(), first_col_left=False):
    n_r, n_c = len(rows), len(rows[0])
    gf = s.shapes.add_table(n_r, n_c, Inches(x), Inches(y), Inches(w),
                            Inches(row_h * n_r))
    tbl = gf.table
    tbl.horz_banding = False
    if col_w:
        tot = float(sum(col_w))
        for j, cw in enumerate(col_w):
            tbl.columns[j].width = Emu(int(Inches(w) * cw / tot))
    for r_i, row in enumerate(rows):
        tbl.rows[r_i].height = Inches(row_h)
        for c_i, val in enumerate(row):
            cell = tbl.cell(r_i, c_i)
            cell.margin_top = cell.margin_bottom = Pt(2)
            cell.margin_left = cell.margin_right = Pt(5)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = WHITE
            p = cell.text_frame.paragraphs[0]
            p.alignment = (PP_ALIGN.LEFT if (c_i == 0 and first_col_left)
                           else PP_ALIGN.CENTER)
            run = p.add_run()
            run.text = str(val)
            f = run.font
            f.size = Pt(font)
            f.name = "Calibri"
            f.bold = (r_i == 0) or ((r_i, c_i) in bold_cells)
            f.color.rgb = INK
    for yy in (y, y + row_h, y + row_h * n_r):
        line = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(yy),
                                  Inches(w), Inches(0.012))
        line.fill.solid()
        line.fill.fore_color.rgb = RULE_DARK
        line.line.fill.background()
        line.shadow.inherit = False
    return tbl


def metrics_row(s, items, x, y, w, num_size=30, lab_size=11):
    col = w / len(items)
    for i, (num, lab) in enumerate(items):
        cx = x + i * col
        text(s, cx, y, col - 0.30, 0.60, num, size=num_size, color=INK,
             bold=True)
        text(s, cx, y + 0.64, col - 0.30, 0.60, lab, size=lab_size,
             color=GRAY)


TMPDIR = None


def eq_png(tex, fs=24):
    fig = plt.figure(figsize=(0.5, 0.5))
    fig.text(0.5, 0.5, tex, fontsize=fs, ha="center", va="center",
             color="#1a1a1a")
    path = Path(TMPDIR) / f"eq_{abs(hash(tex)) % 10**8}.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.06,
                transparent=True)
    plt.close(fig)
    return path


def eq(s, tex, x, y, max_w, max_h, fs=24):
    pic = s.shapes.add_picture(str(eq_png(tex, fs)), Inches(x), Inches(y),
                               height=Inches(max_h))
    if pic.width > Inches(max_w):
        ratio = Inches(max_w) / pic.width
        pic.width = int(pic.width * ratio)
        pic.height = int(pic.height * ratio)
    pic.left = int(Inches(x) + (Inches(max_w) - pic.width) / 2)
    pic.top = int(Inches(y) + (Inches(max_h) - pic.height) / 2)
    return pic


EQ_ENET = (r"$\min_{w,b}\;\frac{1}{n}\sum_i \ell(y_i,\sigma(x_i^{T}w+b))"
           r"+\frac{1}{2C}\left[(1-\rho)||w||_2^2+\rho|w|_1\right]$")
EQ_ELKAN = r"$t^{*} \;=\; \frac{30}{600\,(1+0.30)} \;=\; 0.0385$"


def build():
    with tempfile.TemporaryDirectory() as td:
        global TMPDIR
        TMPDIR = td

        # 1 · Title
        s = new_slide()
        text(s, MX, 1.55, 11.3, 0.35,
             "PROJECT 9  ·  TELECOM CUSTOMER CHURN  ·  DEFENSE",
             size=12, color=GRAY)
        text(s, MX, 1.95, 11.3, 1.7,
             "From Churn Probability\nto Retention Decision",
             size=40, color=INK, bold=True)
        text(s, MX, 3.65, 11.3, 0.5,
             "A calibrated churn model, a retention cost matrix, and one threshold",
             size=18, color=GRAY)
        text(s, MX, 4.35, 11.3, 0.4, "Kensima2   ·   November 2026",
             size=14, color=LIGHT)

        # 2 · Agenda
        s = new_slide()
        text(s, MX, 0.34, SW.inches - 2 * MX, 0.30, "AGENDA", size=11,
             color=GRAY)
        text(s, MX, 0.64, SW.inches - 2 * MX, 0.72,
             "The argument in four parts", size=28, color=INK, bold=True)
        rule(s, 1.44)
        numbered(s, [
            "Source data: 7,043 customers, a fixed 300-row holdout, and label noise.",
            "Regression model: why EN-LR, how it is fitted, imbalance, calibration, interpretation.",
            "Retention cost model: the $30 / $600 / 0.30 matrix, Elkan, and the scenario sweep.",
            "Integration: calibrated probability, one threshold, one decision.",
        ], MX, 1.65, 12.1, 3.3, size=17, gap=14)
        text(s, MX, 3.95, 12.1, 0.8,
             "Four requirements from the brief: imbalance, calibration, "
             "interpretation, and a cost-derived threshold.",
             size=14, color=GRAY)
        footer_label(s, "Agenda")

        # 3 · Source data + protocol
        s = new_slide()
        header(s, 1, "Data and evaluation protocol")
        text(s, MX, 1.60, 12.1, 0.4,
             "7,043 rows  →  300 holdout / 6,743 train  →  38 conflicts "
             "dropped  →  6,705 OOF", size=13.5, color=GRAY)
        add_table(s, [
            ["Item", "Value"],
            ["Rows × columns", "7,043 × 21"],
            ["Churn", "1,869 (26.5%)"],
            ["Holdout / training", "300 / 6,743"],
            ["Conflicts dropped", "38"],
            ["OOF rows", "6,705"],
            ["Imputed charges", "11 (all tenure 0)"],
        ], MX, 2.15, 5.3, col_w=[1.5, 1], font=12.5, row_h=0.36,
            first_col_left=True)
        bullets(s, [
            (0, "TotalCharges: ", "11 blanks, all tenure = 0. Mean of the "
             "6,732 billed training rows, $2,283.09; the holdout is excluded "
             "from the reference."),
            (0, "Label noise: ", "18 groups (42 rows) share a feature vector "
             "and disagree on churn. 38 are in train, 4 in holdout; only the "
             "training rows are dropped."),
            (0, "No leakage channel: ", "row order vs churn 0.010, customerID "
             "prefix −0.017; the ID never reaches the encoder."),
        ], 6.35, 2.15, 6.35, 3.6, size=13.5, gap=10)
        text(s, 6.35, 4.85, 6.35, 0.5,
             "No number in the report is selected on the holdout.",
             size=12, color=GRAY)
        footer(s, 1)

        # 4 · Churn rates
        s = new_slide()
        header(s, 1, "Churn rates by service")
        picture(s, "fig1_churn_by_service.png", 2.45, 1.55, 8.4, 3.55)
        metrics_row(s, [
            ("42.7% vs 2.8%", "month-to-month vs two-year contracts"),
            ("41.9%", "fiber optic; DSL 19.0%, no internet 7.4%"),
            ("≈ 3×", "no OnlineSecurity 41.8% vs 14.6%; no TechSupport 41.6% vs 15.2%"),
        ], MX, 5.35, 12.1, num_size=24, lab_size=10.5)
        text(s, MX, 6.45, 12.1, 0.5,
             "Label-noise ceiling: 18 conflicting groups; HGB scores below LR "
             "on the same folds. A bare 0.90 accuracy is not attainable honestly.",
             size=11, color=GRAY)
        footer(s, 1)

        # 5 · Why LR
        s = new_slide()
        header(s, 2, "Why logistic regression")
        add_table(s, [
            ["Model", "ROC-AUC", "Balanced", "acc@t*", "log-loss", "ECE"],
            ["HGB", "0.8375", "0.7515", "0.8034", "0.4734", "0.1055"],
            ["RF", "0.8276", "0.7351", "0.7916", "0.5013", "0.0815"],
            ["EN-LR", "0.8480", "0.7686", "0.8100", "0.4859", "0.1480"],
        ], MX, 1.70, 7.2, col_w=[1.1, 1, 1, 1, 1, 0.9], font=12.5,
            row_h=0.42, bold_cells={(3, 0), (3, 1), (3, 2), (3, 3)})
        text(s, MX, 3.55, 7.2, 0.6,
             "6,705 OOF rows, identical folds. Balanced accuracy at 0.5; t* "
             "is each model's accuracy-optimal threshold.", size=10.5,
             color=LIGHT)
        bullets(s, [
            (0, "EN-LR wins on ranking: ", "AUC 0.8480, balanced 0.7686, "
             "accuracy at its own optimum 0.8100."),
            (0, "HGB wins log-loss/ECE ", "but gives up 0.0105 AUC. "
             "Calibration will close that gap."),
            (0, "RF is behind on every ranking metric.", ""),
        ], 8.15, 1.70, 4.55, 3.9, size=13.5, gap=12)
        footer(s, 2)

        # 6 · How the regression is fitted
        s = new_slide()
        header(s, 2, "How the regression is fitted")
        text(s, MX, 1.60, 12.1, 0.4,
             "Raw 19  →  engineered 40  →  encoded 64", size=13.5, color=GRAY)
        eq(s, EQ_ENET, MX, 2.05, 12.1, 0.85, fs=21)
        bullets(s, [
            (0, "C = 0.1, ρ = 0.5: ", "elastic net; the L1 term drops weak "
             "service levels, the L2 term stabilises the rest."),
            (0, "class_weight = balanced; ", "the next slide shows what that "
             "actually does."),
        ], MX, 3.35, 5.9, 2.5, size=13, gap=10)
        bullets(s, [
            (0, "5-fold OOF on 6,705 rows; ", "the encoder, scaler and model "
             "are fitted inside each fold, so no validation row leaks."),
            (0, "The holdout is untouched ", "until the threshold is frozen."),
        ], 6.85, 3.35, 5.85, 2.5, size=13, gap=10)
        footer(s, 2)

        # 7 · Class weighting
        s = new_slide()
        header(s, 2, "Class weighting moves the scale")
        add_table(s, [
            ["Arm", "ROC-AUC", "acc@0.5", "bal@0.5", "log-loss", "Brier", "ECE"],
            ["Untreated", "0.8485", "0.8091", "0.7194", "0.4119", "0.1335", "0.0100"],
            ["Balanced", "0.8480", "0.7575", "0.7686", "0.4859", "0.1623", "0.1480"],
            ["SMOTE (0.5)", "0.8482", "0.8012", "0.7479", "0.4194", "0.1365", "0.0453"],
        ], MX, 1.70, 12.1, col_w=[1.3, 1, 1, 1, 1, 1, 0.9], font=12.5,
            row_h=0.40, bold_cells={(2, 3)})
        bullets(s, [
            (0, "AUC is flat: ", "0.8485 / 0.8480 / 0.8482. The treatment "
             "does not change who is ranked above whom."),
            (0, "Balanced lifts bal@0.5 0.719 → 0.769 ", "but costs ordinary "
             "accuracy and pushes ECE to 0.148."),
            (0, "SMOTE sits between; ", "no ranking gain, extra dependency "
             "and time."),
        ], MX, 3.55, 12.1, 2.4, size=13.5, gap=10)
        text(s, MX, 5.95, 12.1, 0.5,
             "So the weighting choice is a calibration choice. The next slide "
             "shows the fix.", size=12, color=GRAY)
        footer(s, 2)

        # 8 · Calibration
        s = new_slide()
        header(s, 2, "Platt calibration restores the scale")
        picture(s, "fig2_calibration.png", 0.55, 1.65, 7.3, 4.3,
                caption="OOF (6,705 rows) and holdout (300 rows). The balanced "
                        "raw scores sit below the diagonal; Platt restores them.")
        add_table(s, [
            ["Metric", "Raw", "Platt"],
            ["log-loss", "0.486", "0.413"],
            ["Brier", "0.162", "0.134"],
            ["ECE", "0.148", "0.013"],
        ], 8.05, 1.70, 4.6, col_w=[1.2, 1, 1], font=13, row_h=0.40,
            first_col_left=True)
        text(s, 8.05, 3.65, 4.6, 1.9,
             "Full-OOF Platt fit: a = 1.0023, b = −1.0182. A slope of one and "
             "a pure intercept shift. Isotonic does worse: AUC 0.848 → 0.844, "
             "log-loss 0.413 → 0.423.", size=12, color=GRAY)
        footer(s, 2)

        # 9 · Interpretation
        s = new_slide()
        header(s, 2, "What drives churn: contract, tenure, internet")
        picture(s, "fig4_importance.png", 0.50, 1.60, 7.5, 4.4,
                caption="Left: permutation importance on 300 holdout rows, "
                        "20 repeats, ROC-AUC drop. Right: standardised "
                        "elastic-net coefficients.")
        bullets(s, [
            (0, "Month-to-month +0.62, two-year −0.41, ", "fiber +0.38, "
             "no internet −0.38."),
            (0, "Security and support are protective: ", "−0.37 and −0.28. "
             "Streaming and multiple lines are positive because they bundle "
             "with fiber."),
            (0, "Permutation agrees: ", "Contract 0.074 > tenure 0.072 > "
             "InternetService 0.065, then a sharp drop."),
        ], 8.25, 1.70, 4.45, 3.7, size=12.5, gap=10)
        text(s, 8.25, 5.55, 4.45, 1.0,
             "Caveat: 300 rows make the error bars wide; the engineered "
             "charge features absorb TotalCharges/MonthlyCharges.",
             size=11, color=GRAY)
        footer(s, 2)

        # 10 · Cost matrix
        s = new_slide()
        header(s, 3, "The cost matrix sets the threshold")
        add_table(s, [
            ["", "no offer", "offer"],
            ["stays", "$0", "−$30"],
            ["churns", "−$600", "+$150"],
        ], MX, 1.65, 5.1, col_w=[1.2, 1, 1], font=14, row_h=0.44,
            first_col_left=True)
        eq(s, EQ_ELKAN, MX, 3.20, 5.1, 0.75, fs=23)
        bullets(s, [
            (0, "Ship 0.038. ", "The OOF expected-profit curve peaks there; "
             "Elkan's closed form is 0.0385."),
            (0, "The realized OOF argmax is 0.034, ", "a $750 difference on "
             "$143k; the curve is flat between 0.030 and 0.040."),
            (0, "The agreement between the two is a calibration check. ",
             "If the scores were miscalibrated, the two would diverge."),
        ], MX, 4.20, 5.3, 2.6, size=12, gap=8)
        picture(s, "fig3_threshold.png", 6.15, 1.65, 6.55, 4.7)
        footer(s, 3)

        # 11 · Holdout policy
        s = new_slide()
        header(s, 3, "What the threshold is worth")
        add_table(s, [
            ["Policy", "t", "Offers", "Recall", "Profit"],
            ["none", "n/a", "0", "0.00", "−$48,000"],
            ["default", "0.500", "49", "0.49", "−$19,050"],
            ["shipped", "0.038", "230", "1.00", "+$7,500"],
            ["Elkan", "0.0385", "229", "1.00", "+$7,530"],
            ["all", "n/a", "300", "1.00", "+$5,400"],
        ], MX, 1.65, 6.0, col_w=[1.3, 1, 0.9, 0.9, 1.1], font=12.5,
            row_h=0.42, bold_cells={(3, 0), (3, 1), (3, 2), (3, 3), (3, 4)})
        text(s, MX, 4.35, 6.0, 1.2,
             "300 customers, 80 churners, scored once. At 0.038, accuracy is "
             "0.500 because the matrix pays for recall.",
             size=11.5, color=GRAY)
        picture(s, "fig6_policy_profit.png", 6.75, 1.65, 5.95, 4.7)
        footer(s, 3)

        # 12 · Scenarios
        s = new_slide()
        header(s, 3, "It only pays under some cost assumptions")
        add_table(s, [
            ["Offer", "Churn value", "p_save", "Elkan t", "Offers", "Profit @ Elkan"],
            ["$10", "$1,000", "0.30", "0.0077", "290", "+$21,100"],
            ["$30", "$1,000", "0.30", "0.0231", "251", "+$16,470"],
            ["$30", "$600", "0.30", "0.0385", "229", "+$7,530"],
            ["$30", "$600", "0.11", "0.0450", "217", "−$1,896"],
            ["$50", "$200", "0.30", "0.1923", "141", "−$4,070"],
        ], MX, 1.55, 12.1, col_w=[1, 1.2, 1, 1, 1, 1.3], font=12.5,
            row_h=0.40, bold_cells={(3, 0), (3, 1), (3, 2), (3, 3), (3, 4), (3, 5)})
        bullets(s, [
            (0, "Elkan threshold across 15 scenarios: ",
             "0.0077 to 0.1923, always far below 0.5."),
            (0, "Profit across the grid: ",
             "−$4.1k to +$21.1k. It pays only when the churn value is high "
             "relative to the offer and the save rate."),
        ], MX, 4.50, 12.1, 1.8, size=13, gap=8)
        text(s, MX, 6.25, 12.1, 0.5,
             "We report the grid, not a single optimum. The full 15-row grid "
             "is in the paper, Appendix C.", size=11, color=GRAY)
        footer(s, 3)

        # 13 · What 0.30 means
        s = new_slide()
        header(s, 3, "What 0.30 means")
        text(s, MX, 1.58, 12.1, 0.45,
             "0.30 is the conditional save rate among offered at-risk "
             "customers, not the ITT effect.", size=13.5, color=GRAY)
        add_table(s, [
            ["p_save", "Profit @ Elkan"],
            ["0.10", "−$2,370"],
            ["0.11", "−$1,896"],
            ["0.20", "+$2,940"],
            ["0.26", "+$5,670"],
            ["0.30", "+$7,530"],
        ], MX, 2.15, 3.9, col_w=[1, 1.4], font=12.5, row_h=0.37,
            bold_cells={(2, 0), (2, 1), (4, 0), (4, 1), (5, 0), (5, 1)})
        text(s, MX, 4.55, 3.9, 0.4, "Break-even: p_save ≈ 0.145.",
             size=11, color=GRAY)
        bullets(s, [
            (0, "Peer-reviewed anchor: ", "Godinho de Matos et al. (2018), "
             "Marketing Science: likely churners 17.2% → 15.3% (ITT, −1.9 pp); "
             "34% received an offer. Implied conditional rate 0.11 to 0.32."),
            (0, "Industry: ", "Ultra Mobile 68% → 50% churn (~0.265); Verizon "
             "33% acceptance; Arbo 38.4%. Vendor-reported."),
            (0, "Survey upper bound: ", "47% would stay for a lower price "
             "(Simon-Kucher 2026; stated preference, not causal)."),
        ], 4.95, 2.15, 7.75, 3.3, size=12.5, gap=10)
        text(s, 4.95, 4.05, 7.75, 1.0,
             "Profitable at 0.26 to 0.30 (+$5.7k to +$7.5k); roughly "
             "break-even to negative at 0.11 (−$1.9k).", size=12, color=GRAY)
        footer(s, 3)

        # 14 · Integration
        s = new_slide()
        header(s, 4, "Putting the two models together")
        text(s, MX, 1.60, 12.1, 0.4,
             "Data  →  EN-LR  →  Platt  →  cost matrix  →  threshold 0.038  "
             "→  decision", size=13.5, color=GRAY)
        metrics_row(s, [
            ("0.8777", "holdout ROC-AUC (300 rows)"),
            ("+$7,500", "profit at 0.038; −$19,050 at 0.5"),
            ("+0.0682", "ΔAUC vs Jev [0.0303, 0.1055]"),
        ], MX, 2.45, 12.1, num_size=30, lab_size=11)
        text(s, MX, 3.55, 12.1, 0.4,
             "Policy: 230 offers, recall 1.00, precision 0.35.",
             size=13, color=INK)
        text(s, MX, 4.15, 12.1, 1.8,
             "The conclusion depends on one assumption: 0.30 is the "
             "conditional save rate among offered at-risk customers. The "
             "peer-reviewed range is 0.11 to 0.32; break-even is 0.145. "
             "Profitable at 0.26 to 0.30, roughly break-even to negative at "
             "0.11. A randomised offer experiment is the only way to estimate "
             "the true rate.", size=13, color=GRAY)
        footer(s, 4)

        # 15 · References and questions
        s = new_slide()
        header(s, 4, "References and questions")
        refs_left = [
            "[1]  IBM. Telco Customer Churn. Kaggle dataset.",
            "[2]  scikit-learn. Post-tuning the decision threshold for "
            "cost-sensitive learning (example).",
            "[3]  Godinho de Matos, Ferreira & Belo (2018). Target the Ego or "
            "Target the Group. Marketing Science 37(5). "
            "doi:10.1287/mksc.2018.1099",
            "[4]  Ascarza, Iyengar & Schleicher (2015). The Perils of "
            "Proactive Churn Prevention. JMR. doi:10.1509/jmr.13.0483",
            "[5]  Ascarza (2018). Retention Futility. JMR. "
            "doi:10.1509/jmr.16.0163",
            "[6]  Ultra Mobile / Exacaster (2019). Customer Retention "
            "Solution case study.",
        ]
        refs_right = [
            "[7]  Simon-Kucher (2026). Global Telecom Study 2026.",
            "[8]  Verizon Business Group / The Drum (2023). AI save-engine "
            "case study.",
            "[9]  Arbo.ai. Regional telecom churn case study.",
            "[10]  Elkan (2001). The Foundations of Cost-Sensitive Learning. "
            "IJCAI.",
            "[11]  Platt (1999). Probabilistic Outputs for SVMs.",
            "[12]  Niculescu-Mizil & Caruana (2005). Predicting Good "
            "Probabilities. ICML.",
        ]
        for x, refs in ((MX, refs_left), (6.85, refs_right)):
            box = s.shapes.add_textbox(Inches(x), Inches(1.65), Inches(5.9),
                                       Inches(4.4))
            tf = box.text_frame
            tf.word_wrap = True
            for i, rtxt in enumerate(refs):
                p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
                p.space_after = Pt(9)
                r = p.add_run()
                r.text = rtxt
                r.font.size = Pt(11)
                r.font.name = "Calibri"
                r.font.color.rgb = INK
        text(s, MX, 6.25, 12.1, 0.8,
             "Questions and discussion. Paper: report/final_report.pdf. "
             "Pipeline: experiments_holdout.py. Rebuilds from the raw CSV in "
             "about 2 minutes, seed 42.", size=12, color=GRAY)
        footer_label(s, "Discussion")

        prs.save(OUT)
    print(f"wrote {OUT} with {PAGE} slides")


if __name__ == "__main__":
    build()
