#!/usr/bin/env python3
"""Build report/presentation.pptx, the 15-slide defense deck.

Layout: title on top, then two columns. The left column holds a chart or a
table; the right column holds four or fewer bullet points. The palette is
the original one (navy title, brick kicker, light table header, cream note),
but without cards, rounded boxes, or drop shadows.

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

NAVY = RGBColor(0x16, 0x32, 0x4F)
INK = RGBColor(0x1C, 0x27, 0x33)
GRAY = RGBColor(0x6B, 0x72, 0x80)
LIGHT = RGBColor(0x9C, 0xA3, 0xAF)
BRICK = RGBColor(0xB0, 0x3A, 0x2E)
GOLD = RGBColor(0xE8, 0xB0, 0x4B)
PANEL = RGBColor(0xF2, 0xF5, 0xF8)
CREAM = RGBColor(0xFD, 0xF6, 0xEC)
BROWN = RGBColor(0x5A, 0x4A, 0x2F)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
SKY = RGBColor(0xC4, 0xD2, 0xE0)
STEEL = RGBColor(0x8F, 0xA7, 0xBD)

SW, SH = Inches(13.333), Inches(7.5)
MX = 0.62
LW = 6.55          # left column width
RX = 7.45          # right column x
RW = 5.25          # right column width

PARTS = {1: "1 · Source data",
         2: "2 · Regression model",
         3: "3 · Retention cost model",
         4: "4 · Integration"}

prs = Presentation()
prs.slide_width, prs.slide_height = SW, SH
BLANK = prs.slide_layouts[6]
PAGE = 0


def new_slide(bg=WHITE):
    global PAGE
    PAGE += 1
    s = prs.slides.add_slide(BLANK)
    rect = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SW, SH)
    rect.fill.solid()
    rect.fill.fore_color.rgb = bg
    rect.line.fill.background()
    rect.shadow.inherit = False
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


def rule(s):
    line = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(MX), Inches(1.42),
                              Inches(0.75), Inches(0.035))
    line.fill.solid()
    line.fill.fore_color.rgb = NAVY
    line.line.fill.background()
    line.shadow.inherit = False


def header(s, part, title):
    text(s, MX, 0.34, SW.inches - 2 * MX, 0.30, PARTS[part].upper(),
         size=12, color=BRICK, bold=True)
    text(s, MX, 0.66, SW.inches - 2 * MX, 0.72, title, size=30,
         color=NAVY, bold=True)
    rule(s)


def footer_label(s, label):
    text(s, MX, 7.12, 7.5, 0.3, label, size=9.5, color=LIGHT)
    text(s, SW.inches - MX - 1.2, 7.12, 1.2, 0.3, str(PAGE), size=9.5,
         color=LIGHT, align=PP_ALIGN.RIGHT)


def footer(s, part):
    footer_label(s, PARTS[part])


def bullets(s, items, x, y, w, h, size=17, gap=11):
    box = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    first = True
    for lead, rest in items:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_after = Pt(gap)
        rb = p.add_run()
        rb.text = "\u2022  "
        rb.font.size = Pt(size)
        rb.font.bold = True
        rb.font.name = "Calibri"
        rb.font.color.rgb = BRICK
        r1 = p.add_run()
        r1.text = lead
        r1.font.size = Pt(size)
        r1.font.bold = True
        r1.font.name = "Calibri"
        r1.font.color.rgb = INK
        if rest:
            r2 = p.add_run()
            r2.text = rest
            r2.font.size = Pt(size)
            r2.font.bold = False
            r2.font.name = "Calibri"
            r2.font.color.rgb = INK
    return box


def numbered(s, items, x, y, w, h, size=19, gap=13):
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
    pic.left = int(Inches(x))
    pic.top = int(Inches(y))
    if caption:
        cap_y = pic.top / 914400 + pic.height / 914400 + 0.07
        text(s, x, cap_y, max_w, 0.55, caption, size=11,
             color=GRAY)
    return pic


def note(s, x, y, w, h, txt, size=13):
    bg = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    bg.fill.solid()
    bg.fill.fore_color.rgb = CREAM
    bg.line.fill.background()
    tf = bg.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.20)
    tf.margin_right = Inches(0.12)
    tf.margin_top = Inches(0.10)
    tf.margin_bottom = Inches(0.08)
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = txt
    r.font.size = Pt(size)
    r.font.name = "Calibri"
    r.font.color.rgb = BROWN
    strip = s.shapes.add_textbox(Inches(x), Inches(y), Inches(0.045),
                                 Inches(h))
    strip.fill.solid()
    strip.fill.fore_color.rgb = GOLD
    strip.line.fill.background()


def add_table(s, rows, x, y, w, col_w=None, font=14, row_h=0.40,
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
            cell.fill.fore_color.rgb = PANEL if r_i == 0 else WHITE
            p = cell.text_frame.paragraphs[0]
            p.alignment = (PP_ALIGN.LEFT if (c_i == 0 and first_col_left)
                           else PP_ALIGN.CENTER)
            run = p.add_run()
            run.text = str(val)
            f = run.font
            f.size = Pt(font)
            f.name = "Calibri"
            f.bold = (r_i == 0) or ((r_i, c_i) in bold_cells)
            f.color.rgb = NAVY if r_i == 0 else INK
    for yy in (y, y + row_h, y + row_h * n_r):
        line = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(yy),
                                  Inches(w), Inches(0.012))
        line.fill.solid()
        line.fill.fore_color.rgb = NAVY
        line.line.fill.background()
        line.shadow.inherit = False
    return tbl


TMPDIR = None


def eq_png(tex, fs=24):
    fig = plt.figure(figsize=(0.5, 0.5))
    fig.text(0.5, 0.5, tex, fontsize=fs, ha="center", va="center",
             color="#16324f")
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
    pic.left = int(Inches(x))
    pic.top = int(Inches(y))
    return pic


EQ_ENET = (r"$\min_{w,b}\;\frac{1}{n}\sum_i \ell(y_i,\sigma(x_i^{T}w+b))"
           r"+\frac{1}{2C}\left[(1-\rho)||w||_2^2+\rho|w|_1\right]$")
EQ_ELKAN = r"$t^{*} \;=\; \frac{30}{600\,(1+0.30)} \;=\; 0.0385$"


def build():
    with tempfile.TemporaryDirectory() as td:
        global TMPDIR
        TMPDIR = td

        # 1 · Title
        s = new_slide(NAVY)
        text(s, MX, 1.55, 11.3, 0.35,
             "PROJECT 9  ·  TELECOM CUSTOMER CHURN  ·  DEFENSE",
             size=13, color=GOLD, bold=True)
        text(s, MX, 1.95, 11.3, 1.7,
             "From Churn Probability\nto Retention Decision",
             size=40, color=WHITE, bold=True)
        text(s, MX, 3.65, 11.3, 0.5,
             "A calibrated churn model, a retention cost matrix, and one threshold",
             size=19, color=SKY)
        text(s, MX, 4.35, 11.3, 0.4, "Kensima2   ·   November 2026",
             size=14, color=STEEL)

        # 2 · Agenda
        s = new_slide()
        text(s, MX, 0.34, SW.inches - 2 * MX, 0.30, "AGENDA", size=12,
             color=BRICK, bold=True)
        text(s, MX, 0.66, SW.inches - 2 * MX, 0.72,
             "The argument in four parts", size=30, color=NAVY, bold=True)
        rule(s)
        numbered(s, [
            "Source data: 7,043 customers, a fixed 300-row holdout, and label noise.",
            "Regression model: why EN-LR, how it is fitted, imbalance, calibration, interpretation.",
            "Retention cost model: the $30 / $600 / 0.30 matrix, Elkan, and the scenario sweep.",
            "Integration: calibrated probability, one threshold, one decision.",
        ], MX, 1.65, 6.4, 3.6, size=19, gap=14)
        note(s, 7.45, 1.65, 5.25, 0.95,
             "Four requirements from the brief: imbalance, calibration, "
             "interpretation, and a cost-derived threshold.", size=13)
        footer_label(s, "Agenda")

        # 3 · Source data + protocol
        s = new_slide()
        header(s, 1, "Data and evaluation protocol")
        text(s, MX, 1.60, 12.1, 0.4,
             "7,043 rows  →  300 holdout / 6,743 train  →  38 conflicts "
             "dropped  →  6,705 OOF", size=15, color=GRAY)
        add_table(s, [
            ["Item", "Value"],
            ["Rows × columns", "7,043 × 21"],
            ["Churn", "1,869 (26.5%)"],
            ["Holdout / training", "300 / 6,743"],
            ["Conflicts dropped", "38"],
            ["OOF rows", "6,705"],
            ["Imputed charges", "11 (all tenure 0)"],
        ], MX, 2.10, 6.4, col_w=[1.5, 1], font=14, row_h=0.40,
            first_col_left=True)
        bullets(s, [
            ("TotalCharges: ", "11 blanks, all tenure = 0. Mean of the "
             "6,732 billed training rows, $2,283.09; the holdout is excluded "
             "from the reference."),
            ("Label noise: ", "18 groups (42 rows) share a feature vector and "
             "disagree on churn. 38 are in train, 4 in holdout; only the "
             "training rows are dropped."),
            ("No leakage channel: ", "row order vs churn 0.010, customerID "
             "prefix −0.017; the ID never reaches the encoder."),
            ("One shot: ", "the 300-row holdout is scored once, after the "
             "threshold is frozen."),
        ], RX, 2.10, RW, 4.3, size=15, gap=9)
        footer(s, 1)

        # 4 · Churn rates
        s = new_slide()
        header(s, 1, "Churn rates by service")
        picture(s, "fig1_churn_by_service.png", MX, 1.60, 6.55, 4.55,
                caption="Churn rate by contract, internet technology, online "
                        "security and tech support; all 7,043 customers.")
        bullets(s, [
            ("Month-to-month 42.7% vs two-year 2.8%. ",
             "The contract is the strongest single signal."),
            ("Fiber 41.9%; DSL 19.0%; no internet 7.4%. ",
             "Price and technology move together."),
            ("No OnlineSecurity 41.8% vs 14.6%; no TechSupport 41.6% vs 15.2%. ",
             "The add-ons are protective."),
        ], RX, 1.60, RW, 3.2, size=16, gap=12)
        note(s, RX, 4.30, RW, 1.15,
             "Label-noise ceiling: 18 conflicting groups; HGB scores below LR "
             "on the same folds. A bare 0.90 accuracy is not attainable honestly.",
             size=13)
        footer(s, 1)

        # 5 · Why LR
        s = new_slide()
        header(s, 2, "Why logistic regression")
        add_table(s, [
            ["Model", "ROC-AUC", "Balanced", "acc@t*", "log-loss", "ECE"],
            ["HGB", "0.8375", "0.7515", "0.8034", "0.4734", "0.1055"],
            ["RF", "0.8276", "0.7351", "0.7916", "0.5013", "0.0815"],
            ["EN-LR", "0.8480", "0.7686", "0.8100", "0.4859", "0.1480"],
        ], MX, 1.70, 6.45, col_w=[1.1, 1, 1, 1, 1, 0.9], font=13.5,
            row_h=0.48, bold_cells={(3, 0), (3, 1), (3, 2), (3, 3)})
        text(s, MX, 4.05, 6.45, 0.7,
             "6,705 OOF rows, identical folds. Balanced accuracy at 0.5; t* "
             "is each model's accuracy-optimal threshold.", size=11.5,
             color=GRAY)
        bullets(s, [
            ("EN-LR wins on ranking: ", "AUC 0.8480, balanced 0.7686, "
             "accuracy at its own optimum 0.8100."),
            ("HGB wins log-loss/ECE ", "but gives up 0.0105 AUC. Calibration "
             "will close that gap."),
            ("RF is behind on every ranking metric.", ""),
        ], RX, 1.70, RW, 3.6, size=16, gap=13)
        footer(s, 2)

        # 6 · How the regression is fitted
        s = new_slide()
        header(s, 2, "How the regression is fitted")
        text(s, MX, 1.60, 6.4, 0.4,
             "Raw 19  →  engineered 40  →  encoded 64", size=15, color=GRAY)
        eq(s, EQ_ENET, MX, 2.15, 6.4, 0.85, fs=21)
        text(s, MX, 3.25, 6.4, 1.0,
             "Elastic-net logistic loss on the encoded matrix; the encoder "
             "and scaler are fitted inside each fold.", size=12, color=GRAY)
        bullets(s, [
            ("C = 0.1, ρ = 0.5: ", "the L1 term drops weak service levels; "
             "the L2 term stabilises the rest."),
            ("class_weight = balanced; ", "the next slide shows what that "
             "actually does."),
            ("5-fold OOF on 6,705 rows; ", "no validation row is used to fit "
             "the encoder."),
            ("The holdout is untouched ", "until the threshold is frozen."),
        ], RX, 1.60, RW, 4.4, size=15, gap=10)
        footer(s, 2)

        # 7 · Class weighting
        s = new_slide()
        header(s, 2, "Class weighting moves the scale")
        add_table(s, [
            ["Arm", "AUC", "acc@0.5", "bal@0.5", "log-loss", "Brier", "ECE"],
            ["Untreated", "0.8485", "0.8091", "0.7194", "0.4119", "0.1335", "0.0100"],
            ["Balanced", "0.8480", "0.7575", "0.7686", "0.4859", "0.1623", "0.1480"],
            ["SMOTE (0.5)", "0.8482", "0.8012", "0.7479", "0.4194", "0.1365", "0.0453"],
        ], MX, 1.70, 6.55, col_w=[1.3, 1, 1, 1, 1, 1, 0.9], font=13,
            row_h=0.50, bold_cells={(2, 3)})
        bullets(s, [
            ("AUC is flat: ", "0.8485 / 0.8480 / 0.8482. The treatment does "
             "not change who is ranked above whom."),
            ("Balanced lifts bal@0.5 0.719 → 0.769 ", "but costs ordinary "
             "accuracy and pushes ECE to 0.148."),
            ("SMOTE sits between; ", "no ranking gain, extra dependency and "
             "time."),
            ("So the weighting choice is a calibration choice. ", "The next "
             "slide shows the fix."),
        ], RX, 1.70, RW, 4.4, size=15, gap=10)
        footer(s, 2)

        # 8 · Calibration
        s = new_slide()
        header(s, 2, "Platt calibration restores the scale")
        picture(s, "fig2_calibration.png", MX, 1.60, 6.55, 4.20,
                caption="OOF (6,705 rows) and holdout (300 rows). The balanced "
                        "raw scores sit below the diagonal; Platt restores them.")
        bullets(s, [
            ("log-loss 0.486 → 0.413.", ""),
            ("Brier 0.162 → 0.134.", ""),
            ("ECE 0.148 → 0.013.", ""),
        ], RX, 1.65, RW, 1.8, size=18, gap=10)
        note(s, RX, 3.30, RW, 1.6,
             "Full-OOF Platt fit: a = 1.0023, b = −1.0182. A slope of one and "
             "a pure intercept shift. Isotonic does worse: AUC 0.848 → 0.844, "
             "log-loss 0.413 → 0.423.", size=13)
        footer(s, 2)

        # 9 · Interpretation
        s = new_slide()
        header(s, 2, "What drives churn: contract, tenure, internet")
        picture(s, "fig4_importance.png", MX, 1.60, 6.55, 4.10,
                caption="Left: permutation importance on 300 holdout rows, "
                        "20 repeats, ROC-AUC drop. Right: standardised "
                        "elastic-net coefficients.")
        bullets(s, [
            ("Month-to-month +0.62, two-year −0.41, ", "fiber +0.38, "
             "no internet −0.38."),
            ("Security and support are protective: ", "−0.37 and −0.28. "
             "Streaming and multiple lines are positive because they bundle "
             "with fiber."),
            ("Permutation agrees: ", "Contract 0.074 > tenure 0.072 > "
             "InternetService 0.065, then a sharp drop."),
        ], RX, 1.60, RW, 3.3, size=14, gap=11)
        note(s, RX, 4.05, RW, 1.3,
             "Caveat: 300 rows make the error bars wide; the engineered "
             "charge features absorb TotalCharges/MonthlyCharges.", size=12)
        footer(s, 2)

        # 10 · Cost matrix
        s = new_slide()
        header(s, 3, "The cost matrix sets the threshold")
        picture(s, "fig3_threshold.png", MX, 1.60, 6.55, 4.50,
                caption="OOF profit vs threshold. The default 0.5 is far off-scale.")
        add_table(s, [
            ["", "no offer", "offer"],
            ["stays", "$0", "−$30"],
            ["churns", "−$600", "+$150"],
        ], RX, 1.65, 5.25, col_w=[1.2, 1, 1], font=14, row_h=0.42,
            first_col_left=True)
        eq(s, EQ_ELKAN, RX, 3.10, 5.25, 0.65, fs=21)
        bullets(s, [
            ("Ship 0.038. ", "The expected-profit curve peaks there; Elkan is "
             "0.0385."),
            ("The realized OOF argmax is 0.034, ", "within $750 on $143k."),
            ("Their agreement is a calibration check.", ""),
        ], RX, 3.95, RW, 2.7, size=14, gap=8)
        footer(s, 3)

        # 11 · Holdout policy
        s = new_slide()
        header(s, 3, "What the threshold is worth")
        picture(s, "fig6_policy_profit.png", MX, 1.60, 6.55, 4.50,
                caption="Same model, same 300 customers; only the decision "
                        "rule changes.")
        add_table(s, [
            ["Policy", "t", "Offers", "Profit"],
            ["none", "n/a", "0", "−$48,000"],
            ["default", "0.500", "49", "−$19,050"],
            ["shipped", "0.038", "230", "+$7,500"],
            ["Elkan", "0.0385", "229", "+$7,530"],
            ["all", "n/a", "300", "+$5,400"],
        ], RX, 1.65, 5.25, col_w=[1.2, 0.9, 0.9, 1.2], font=14, row_h=0.42,
            bold_cells={(3, 0), (3, 1), (3, 2), (3, 3)})
        bullets(s, [
            ("230 offers, recall 1.00. ", "Accuracy is 0.500: the matrix pays "
             "for recall."),
            ("Beats the default by $26.5k ", "and intervene-all by $2.1k."),
        ], RX, 4.35, RW, 1.9, size=14, gap=8)
        footer(s, 3)

        # 12 · Scenarios
        s = new_slide()
        header(s, 3, "It only pays under some cost assumptions")
        add_table(s, [
            ["Offer", "Churn value", "p_save", "Elkan t", "Offers", "Profit"],
            ["$10", "$1,000", "0.30", "0.0077", "290", "+$21,100"],
            ["$30", "$1,000", "0.30", "0.0231", "251", "+$16,470"],
            ["$30", "$600", "0.30", "0.0385", "229", "+$7,530"],
            ["$30", "$600", "0.11", "0.0450", "217", "−$1,896"],
            ["$50", "$200", "0.30", "0.1923", "141", "−$4,070"],
        ], MX, 1.65, 6.55, col_w=[0.9, 1.1, 0.9, 1, 0.9, 1.1], font=13,
            row_h=0.46, bold_cells={(3, 0), (3, 1), (3, 2), (3, 3), (3, 4), (3, 5)})
        bullets(s, [
            ("Elkan threshold across 15 scenarios: ", "0.0077 to 0.1923, "
             "always far below 0.5."),
            ("Profit across the grid: ", "−$4.1k to +$21.1k."),
            ("It pays only when the churn value is high ", "relative to the "
             "offer and the save rate."),
        ], RX, 1.65, RW, 3.2, size=15, gap=11)
        note(s, RX, 4.40, RW, 1.1,
             "We report the grid, not a single optimum. The full 15-row grid "
             "is in the paper, Appendix C.", size=13)
        footer(s, 3)

        # 13 · What 0.30 means
        s = new_slide()
        header(s, 3, "What 0.30 means")
        text(s, MX, 1.58, 12.1, 0.4,
             "0.30 is the conditional save rate among offered at-risk "
             "customers, not the ITT effect.", size=15, color=GRAY)
        add_table(s, [
            ["p_save", "Profit @ Elkan"],
            ["0.10", "−$2,370"],
            ["0.11", "−$1,896"],
            ["0.20", "+$2,940"],
            ["0.26", "+$5,670"],
            ["0.30", "+$7,530"],
        ], MX, 2.10, 6.4, col_w=[1, 1.4], font=14, row_h=0.42,
            bold_cells={(2, 0), (2, 1), (4, 0), (4, 1), (5, 0), (5, 1)})
        text(s, MX, 4.80, 6.4, 0.4, "Break-even: p_save ≈ 0.145.",
             size=12, color=GRAY)
        bullets(s, [
            ("Peer-reviewed anchor: ", "Godinho de Matos et al. (2018): likely "
             "churners 17.2% → 15.3% (ITT, −1.9 pp); 34% received an offer. "
             "Implied conditional rate 0.11 to 0.32."),
            ("Industry: ", "Ultra Mobile 68% → 50% churn (~0.265); Verizon "
             "33%; Arbo 38.4%. Vendor-reported."),
            ("Survey upper bound: ", "47% would stay for a lower price "
             "(Simon-Kucher 2026; stated preference)."),
        ], RX, 1.95, RW, 3.3, size=14, gap=10)
        note(s, RX, 4.05, RW, 1.0,
             "Profitable at 0.26 to 0.30 (+$5.7k to +$7.5k); roughly "
             "break-even to negative at 0.11 (−$1.9k).", size=13)
        footer(s, 3)

        # 14 · Integration
        s = new_slide()
        header(s, 4, "Putting the two models together")
        add_table(s, [
            ["Step", "What happens"],
            ["Data", "7,043 → 6,705 OOF"],
            ["EN-LR", "64 features; balanced"],
            ["Platt", "a = 1.0023; b = −1.0182"],
            ["Cost", "$30 / $600 / 0.30"],
            ["Threshold", "0.038 (Elkan 0.0385)"],
            ["Decision", "230 offers; recall 1.00"],
        ], MX, 1.65, 6.4, col_w=[1.2, 2.2], font=14, row_h=0.43,
            first_col_left=True)
        bullets(s, [
            ("Holdout ROC-AUC 0.8777.", ""),
            ("Profit +$7,500 at 0.038; ", "−$19,050 at 0.5."),
            ("ΔAUC vs Jev +0.0682 ", "[0.0303, 0.1055]."),
        ], RX, 1.65, RW, 2.4, size=17, gap=11)
        note(s, RX, 3.55, RW, 1.4,
             "The conclusion depends on one assumption: 0.30 is the "
             "conditional save rate among offered at-risk customers. The "
             "peer-reviewed range is 0.11 to 0.32; break-even is 0.145. A "
             "randomised offer experiment is the only way to estimate the "
             "true rate.", size=13)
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
            box = s.shapes.add_textbox(Inches(x), Inches(1.60), Inches(5.9),
                                       Inches(4.4))
            tf = box.text_frame
            tf.word_wrap = True
            for i, rtxt in enumerate(refs):
                p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
                p.space_after = Pt(9)
                r = p.add_run()
                r.text = rtxt
                r.font.size = Pt(12)
                r.font.name = "Calibri"
                r.font.color.rgb = INK
        note(s, MX, 6.10, 12.1, 0.75,
             "Questions and discussion. Paper: report/final_report.pdf. "
             "Pipeline: experiments_holdout.py. Rebuilds from the raw CSV in "
             "about 2 minutes, seed 42.", size=12)
        footer_label(s, "Discussion")

        prs.save(OUT)
    print(f"wrote {OUT} with {PAGE} slides")


if __name__ == "__main__":
    build()
