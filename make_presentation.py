#!/usr/bin/env python3
"""Build report/presentation.pptx, the 10-minute cut of the defense deck.

Mirrors report/slides.html: 15 slides, no section dividers. Title, then the
argument in one pass (problem, approach, data, method, results, limits),
then references and Q&A. Reuses the figure PNGs in report/figures/;
equations are re-rendered as transparent PNGs with matplotlib mathtext
(python-pptx cannot embed SVG).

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
FIG = ROOT / "report" / "figures"
OUT = ROOT / "report" / "presentation.pptx"

NAVY = RGBColor(0x16, 0x32, 0x4F)
NAVY2 = RGBColor(0x24, 0x44, 0x67)
INK = RGBColor(0x1C, 0x27, 0x33)
GRAY = RGBColor(0x55, 0x60, 0x6C)
LIGHT = RGBColor(0x6A, 0x6A, 0x6A)
BRICK = RGBColor(0xB0, 0x3A, 0x2E)
GREEN = RGBColor(0x1E, 0x7B, 0x3C)
GOLD = RGBColor(0xE8, 0xB0, 0x4B)
PANEL = RGBColor(0xF2, 0xF5, 0xF8)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
SKY = RGBColor(0xC4, 0xD2, 0xE0)
STEEL = RGBColor(0x8F, 0xA7, 0xBD)
CREAM = RGBColor(0xFD, 0xF6, 0xEC)
BROWN = RGBColor(0x5A, 0x4A, 0x2F)

SW, SH = Inches(13.333), Inches(7.5)
MX = 0.62

PARTS = {1: "Introduction",
         2: "Data & Method",
         3: "Results",
         4: "Discussion"}

prs = Presentation()
prs.slide_width, prs.slide_height = SW, SH
BLANK = prs.slide_layouts[6]
PAGE = 0


def new_slide(bg=WHITE):
    global PAGE
    PAGE += 1
    s = prs.slides.add_slide(BLANK)
    r = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SW, SH)
    r.fill.solid()
    r.fill.fore_color.rgb = bg
    r.line.fill.background()
    r.shadow.inherit = False
    return s


def text(s, x, y, w, h, runs, size=18, color=INK, bold=False,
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


def header(s, part, topic, title, title_size=29):
    kick = PARTS[part].upper()
    if topic:
        kick += "  ·  " + topic.upper()
    text(s, MX, 0.34, SW.inches - 2 * MX, 0.32, kick, size=12.5,
         color=BRICK, bold=True)
    text(s, MX, 0.66, SW.inches - 2 * MX, 0.85, title, size=title_size,
         color=NAVY, bold=True)


def footer(s, part):
    text(s, MX, 7.08, 7.5, 0.3, PARTS[part], size=10.5, color=LIGHT)
    text(s, SW.inches - MX - 1.2, 7.08, 1.2, 0.3, str(PAGE), size=10.5,
         color=LIGHT, align=PP_ALIGN.RIGHT)


def bullets(s, items, x, y, w, h, size=17, gap=9):
    box = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    first = True
    for level, lead, rest in items:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_after = Pt(gap)
        p.level = level
        sz = size if level == 0 else size - 2
        bullet = "\u2022  " if level == 0 else "\u2013  "
        r = p.add_run()
        r.text = bullet + lead
        r.font.size = Pt(sz)
        r.font.bold = True
        r.font.name = "Calibri"
        r.font.color.rgb = INK if level == 0 else GRAY
        if rest:
            r2 = p.add_run()
            r2.text = rest
            r2.font.size = Pt(sz)
            r2.font.bold = False
            r2.font.name = "Calibri"
            r2.font.color.rgb = INK if level == 0 else GRAY
    return box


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
        text(s, x, y + max_h + 0.02, max_w, 0.5, caption, size=11,
             color=LIGHT, align=PP_ALIGN.CENTER)
    return pic


def add_table(s, rows, x, y, w, col_w=None, font=14, row_h=0.40,
              bold_cells=(), colors=None, first_col_left=False):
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
            cell.margin_left = cell.margin_right = Pt(6)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = WHITE if r_i else PANEL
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
            if colors and (r_i, c_i) in colors:
                f.color.rgb = colors[(r_i, c_i)]
    return tbl


def panel(s, x, y, w, h, num, lab, bg=PANEL, accent=NAVY, num_color=NAVY,
          lab_color=GRAY, num_size=26, lab_size=11.5):
    box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y),
                             Inches(w), Inches(h))
    box.fill.solid()
    box.fill.fore_color.rgb = bg
    box.line.fill.background()
    box.shadow.inherit = False
    strip = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y),
                               Inches(w), Inches(0.05))
    strip.fill.solid()
    strip.fill.fore_color.rgb = accent
    strip.line.fill.background()
    strip.shadow.inherit = False
    text(s, x + 0.14, y + 0.13, w - 0.28, 0.5, num, size=num_size,
         color=num_color, bold=True)
    text(s, x + 0.14, y + 0.13 + num_size / 62, w - 0.28, h - 0.5, lab,
         size=lab_size, color=lab_color)


def warn_box(s, x, y, w, h, txt, size=13):
    b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y),
                           Inches(w), Inches(h))
    b.fill.solid()
    b.fill.fore_color.rgb = CREAM
    b.line.fill.background()
    b.shadow.inherit = False
    text(s, x + 0.18, y + 0.14, w - 0.36, h - 0.28, txt, size=size,
         color=BROWN)


TMPDIR = None


def eq_png(tex, fs=24):
    fig = plt.figure(figsize=(0.5, 0.5))
    fig.text(0.5, 0.5, tex, fontsize=fs, ha="center", va="center",
             color="#1c2733")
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


EQ_DECISION = (r"$\mathrm{intervene} \;\Leftrightarrow\; \hat{p}\,"
               r"g_{\mathrm{TP}} + (1-\hat{p})\, g_{\mathrm{FP}} \;\geq\; "
               r"\hat{p}\, g_{\mathrm{FN}} + (1-\hat{p})\, g_{\mathrm{TN}}$")
EQ_ELKAN = r"$t^{*} \;=\; \frac{c}{v\,(1 + p_{s})}$"
EQ_WEIGHT = r"$w_j \;=\; \frac{n}{K \cdot n_j}$"
EQ_ISOTONIC = (r"$f^{*} \;=\; \mathrm{argmin}_{f} \; \sum_{i=1}^{n} "
               r"\left( y_i - f(s_i) \right)^{2}$")
EQ_TUNED = (r"$t^{*} \;=\; \mathrm{argmax}_{t} \; \frac{1}{K} "
            r"\sum_{k=1}^{K} \pi^{(k)}(t)$")


def build():
    with tempfile.TemporaryDirectory() as td:
        global TMPDIR
        TMPDIR = td

        # 1 · Title
        s = new_slide(NAVY)
        text(s, 1.0, 1.55, 11.3, 0.4,
             "PROJECT 9  ·  TELECOM CUSTOMER CHURN  ·  DEFENSE", size=15,
             color=GOLD, bold=True)
        text(s, 1.0, 2.0, 11.3, 1.7,
             "Cost-Sensitive Churn Prediction and Retention Thresholding",
             size=38, color=WHITE, bold=True)
        text(s, 1.0, 3.6, 11.3, 0.5,
             "What a churn model is worth once retention offers cost money",
             size=19, color=SKY)
        text(s, 1.0, 4.45, 11.3, 0.4,
             "Kensima2   ·   November 2026", size=16, color=STEEL)

        # 2 · Problem
        s = new_slide()
        header(s, 1, "", "Accuracy is the wrong objective")
        bullets(s, [
            (0, "26.5% of the 7,043 customers churn. ",
             "A majority-class classifier scores 73.5% and saves nobody."),
            (0, "The two errors cost different amounts: ",
             "a wasted offer is $30, a lost customer about $600."),
            (0, "A 0.5 cutoff treats them as equal. ",
             "The operating point should come from the cost matrix."),
            (0, "Four requirements: ",
             "handle the imbalance, calibrate the probabilities, explain "
             "the service signal, and choose the threshold from a business "
             "cost matrix."),
        ], MX, 1.75, 6.6, 4.9, size=18, gap=12)
        picture(s, "fig1_class_balance.png", 7.6, 1.9, 5.1, 4.0,
                caption="1,869 churners out of 7,043 customers")
        footer(s, 1)

        # 3 · Approach
        s = new_slide()
        header(s, 1, "", "Two tutorials, one pipeline")
        b1 = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(MX),
                                Inches(1.7), Inches(5.9), Inches(2.05))
        b1.fill.solid()
        b1.fill.fore_color.rgb = PANEL
        b1.line.fill.background()
        b1.shadow.inherit = False
        text(s, MX + 0.22, 1.86, 5.5, 0.6,
             [("IBM telco-customer-churn-on-icp4d: ", {"bold": True}),
              ("data handling", {"color": BRICK, "bold": True})], size=15.5,
             color=NAVY)
        text(s, MX + 0.22, 2.32, 5.5, 1.3,
             "Drop the identifier, coerce TotalCharges, impute the blanks, "
             "hold out a test set, fit a random forest. We changed two "
             "things: impute 0 instead of the column mean, and put tenure "
             "back, which their assembler had dropped.", size=13.5,
             color=GRAY)
        b2 = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(MX),
                                Inches(3.95), Inches(5.9), Inches(1.75))
        b2.fill.solid()
        b2.fill.fore_color.rgb = PANEL
        b2.line.fill.background()
        b2.shadow.inherit = False
        text(s, MX + 0.22, 4.11, 5.5, 0.6,
             [("scikit-learn cost-sensitive example: ", {"bold": True}),
              ("decision layer", {"color": BRICK, "bold": True})], size=15.5,
             color=NAVY)
        text(s, MX + 0.22, 4.57, 5.5, 1.0,
             "A gain-matrix scorer, cross-validated threshold tuning, and "
             "Elkan's closed form, moved from German Credit to a retention "
             "offer.", size=13.5, color=GRAY)
        b3 = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(MX),
                                Inches(5.85), Inches(5.9), Inches(1.2))
        b3.fill.solid()
        b3.fill.fore_color.rgb = PANEL
        b3.line.fill.background()
        b3.shadow.inherit = False
        strip = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(MX),
                                   Inches(5.85), Inches(5.9), Inches(0.05))
        strip.fill.solid()
        strip.fill.fore_color.rgb = BRICK
        strip.line.fill.background()
        strip.shadow.inherit = False
        text(s, MX + 0.22, 6.0, 5.5, 0.3, "What is ours", size=14,
             color=NAVY, bold=True)
        text(s, MX + 0.22, 6.31, 5.5, 0.68,
             "The tutorials give us the cleaning rules and the threshold "
             "machinery. The churn cost matrix, the 13-scenario sweep, and "
             "reading the holdout once are choices this project makes.",
             size=11.5, color=GRAY)
        bullets(s, [
            (0, "Model choice is 5-fold training CV: ",
             "HGB 0.837 against RF 0.826. The holdout chooses nothing."),
            (0, "Baselines: ",
             "no offers, offers to everyone, and the default 0.5."),
            (0, "Elkan lands 0.012 from the CV-tuned threshold. ",
             "That agreement is the calibration check."),
            (0, "13 cost scenarios ",
             "instead of one point estimate."),
        ], 6.95, 1.8, 5.75, 4.9, size=16, gap=14)
        footer(s, 1)

        # 4 · Data
        s = new_slide()
        header(s, 2, "", "IBM Telco: 7,043 customers, 19 features")
        bullets(s, [
            (0, "customerID is dropped. ",
             "TotalCharges is coerced to numbers; the 11 blanks all sit on "
             "tenure = 0."),
            (0, "Filled with 0, not the column mean. ",
             "A customer on tenure = 0 has not been billed yet, and "
             "TotalCharges \u2248 tenure \u00d7 MonthlyCharges."),
            (0, "tenure is kept. ",
             "The official tutorial's assembler omitted it; it is our "
             "second-strongest feature."),
            (0, "Holdout: ",
             "300 IDs at seed 42, shared with the LLM baseline. 297 are "
             "scored by both, and 6,743 rows train."),
            (0, "The fill rule barely matters: ",
             "mean and drop re-runs give holdout AUC 0.865 and 0.864 "
             "against 0.863."),
        ], MX, 1.7, 6.2, 5.1, size=16, gap=8)
        picture(s, "fig3_numeric.png", 7.15, 1.75, 5.55, 4.6,
                caption="Numeric distributions, and the TotalCharges "
                        "redundancy (11 imputed rows at the origin)")
        footer(s, 2)

        # 5 · EDA
        s = new_slide()
        header(s, 2, "exploratory analysis",
               "Service subscriptions hold most of the signal")
        picture(s, "fig2_churn_by_service.png", 1.35, 1.5, 10.6, 3.6)
        panel(s, 0.75, 5.35, 3.8, 1.35, "42.7% vs 2.8%",
              "Month-to-month against two-year contracts",
              num_color=BRICK, accent=BRICK)
        panel(s, 4.75, 5.35, 3.8, 1.35, "41.9%",
              "Fiber-optic customers; DSL 19.0%, no internet 7.4%",
              num_color=BRICK, accent=BRICK)
        panel(s, 8.75, 5.35, 3.8, 1.5, "\u2248 3\u00d7",
              "Churn without OnlineSecurity is 41.8% against 14.6% with it; "
              "TechSupport 41.6% against 15.2%", lab_size=10.5)
        footer(s, 2)

        # 6 · Gain matrix
        s = new_slide()
        header(s, 2, "threshold theory", "The gain matrix sets the rule")
        add_table(s, [
            ["", "no offer", "offer"],
            ["stays", "$0", "\u2212$30"],
            ["churns", "\u2212$600", "+$150"],
        ], MX, 1.8, 5.6, col_w=[1.3, 1, 1], font=17, row_h=0.52,
            colors={(1, 2): BRICK, (2, 1): BRICK, (2, 2): GREEN},
            first_col_left=True)
        text(s, MX, 3.5, 5.8, 0.9,
             "Offer cost c = $30, customer value v = $600, save probability "
             "p_s = 0.3. These are hypothetical; the results slide sweeps 13 "
             "scenarios.", size=12.5, color=GRAY)
        warn_box(s, MX, 4.5, 5.8, 1.1,
                 "An offer only pays on a true churner when p_s > c/v = 0.05.",
                 size=13.5)
        eq(s, EQ_DECISION, 6.8, 1.75, 5.9, 1.0, fs=22)
        eq(s, EQ_ELKAN, 6.8, 3.0, 5.9, 1.05, fs=30)
        bullets(s, [
            (0, "With the matrix in place, ",
             "the decision reduces to a threshold on the churn probability."),
            (0, "Elkan's closed form gives t* = 0.0385, ",
             "and it holds only for calibrated probabilities, which is why "
             "calibration comes first."),
            (0, "With these numbers the rule offers retention above 3.85% ",
             "churn risk, not above 50%."),
        ], 6.8, 4.35, 5.9, 2.4, size=15, gap=10)
        footer(s, 2)

        # 7 · Imbalance and calibration
        s = new_slide()
        header(s, 2, "requirements 1 and 2",
               "Handle imbalance, then calibrate")
        eq(s, EQ_WEIGHT, MX, 1.68, 5.6, 0.7, fs=24)
        bullets(s, [
            (0, "Class weighting, uncalibrated HGB at 0.5: ",
             "recall 0.45 \u2192 0.74, balanced accuracy 0.684 \u2192 0.769, "
             "F1 0.537 \u2192 0.645. Accuracy gives up one point."),
        ], MX, 2.5, 5.6, 1.5, size=14, gap=6)
        eq(s, EQ_ISOTONIC, MX, 3.95, 5.6, 0.75, fs=22)
        bullets(s, [
            (0, "Isotonic calibration, 5-fold out of fold: ",
             "Brier 0.138 \u2192 0.133, ECE 0.089 \u2192 0.063."),
            (0, "It costs 0.007 AUC (0.870 \u2192 0.863). ",
             "What it buys is a probability that means what it says, which "
             "is what the threshold needs."),
        ], MX, 4.85, 5.6, 2.0, size=14, gap=6)
        picture(s, "fig5_calibration.png", 6.7, 1.8, 6.0, 3.4,
                caption="Reliability on the holdout, before and after "
                        "calibration")
        footer(s, 2)

        # 8 · Threshold selection
        s = new_slide()
        header(s, 2, "requirement 4",
               "The threshold comes from training data")
        text(s, MX, 1.6, 5.9, 0.4,
             "Two routes to the same cut: solve for it, or cross-validate it.",
             size=15, color=GRAY)
        eq(s, EQ_TUNED, MX, 2.05, 5.9, 1.0, fs=24)
        bullets(s, [
            (0, "TunedThresholdClassifierCV: ",
             "5-fold CV over the training pool, maximising profit, then "
             "refit at the best cut."),
            (0, "It sits next to Elkan's closed form; ",
             "a wide gap would mean the scores are miscalibrated, so their "
             "agreement is the evidence that calibration worked."),
            (0, "The cut is fixed before the holdout is touched, ",
             "so the profit it earns there is an out-of-sample number."),
        ], MX, 3.25, 5.9, 3.4, size=15, gap=10)
        add_table(s, [
            ["Threshold source", "Value"],
            ["CV-tuned (deployed)", "0.0505"],
            ["Elkan closed form", "0.0385"],
            ["Default", "0.500"],
            ["Prefit on holdout (wrong)", "0.1437"],
        ], 7.0, 1.6, 5.7, col_w=[2.2, 1], font=15, row_h=0.5,
            bold_cells={(1, 0), (1, 1)},
            first_col_left=True)
        warn_box(s, 7.0, 4.3, 5.7, 2.1,
                 "Negative control: fitting the threshold on the holdout "
                 "gives 0.1437 and $7,650 in sample, the highest profit in "
                 "this deck. It comes from holdout noise, not from a better "
                 "rule, and none of it should transfer.", size=13)
        footer(s, 2)

        # 9 · LLM comparison
        s = new_slide()
        header(s, 3, "discrimination",
               "The calibrated model against a zero-shot LLM judge")
        picture(s, "fig4_roc.png", MX, 1.75, 5.3, 4.3,
                caption="297 common holdout IDs. Jev is the zero-shot LLM "
                        "baseline: one rubric'd yes/no question per customer, "
                        "no training data.")
        add_table(s, [
            ["@ 0.5", "HGB calibrated", "Jev LLM"],
            ["ROC-AUC", "0.862", "0.807"],
            ["Accuracy", "0.805", "0.771"],
            ["Balanced accuracy", "0.681", "0.662"],
            ["Precision (churn)", "0.750", "0.607"],
            ["Recall (churn)", "0.413", "0.425"],
            ["F1 (churn)", "0.532", "0.500"],
        ], 6.35, 1.75, 6.3, col_w=[1.6, 1.15, 1], font=14.5, row_h=0.44,
            bold_cells={(1, 1), (2, 1), (3, 1), (4, 1), (6, 1)},
            first_col_left=True)
        text(s, 6.35, 5.15, 6.3, 1.4,
             "The recall gap is one customer out of 80. Jev's scores are "
             "underconfident, with F1 peaking at 0.25, so 0.5 does not mean "
             "50% risk for it.", size=13, color=GRAY)
        footer(s, 3)

        # 10 · Operating points
        s = new_slide()
        header(s, 3, "business", "What the threshold is worth")
        add_table(s, [
            ["Policy", "Threshold", "Offers", "TP", "FP", "FN", "Recall",
             "Profit"],
            ["intervene-none", "n/a", "0", "0", "0", "80", "0.00",
             "\u2212$48,000"],
            ["intervene-all", "n/a", "300", "80", "220", "0", "1.00",
             "+$5,400"],
            ["default cutoff", "0.500", "44", "33", "11", "47", "0.41",
             "\u2212$23,580"],
            ["Elkan closed form", "0.0385", "228", "79", "149", "1", "0.99",
             "+$6,780"],
            ["CV-tuned (deployed)", "0.0505", "216", "79", "137", "1",
             "0.99", "+$7,140"],
            ["prefit on holdout (wrong)", "0.1437", "173", "78", "95", "2",
             "0.98", "(+$7,650)"],
        ], MX, 1.7, SW.inches - 2 * MX,
            col_w=[2.0, 1.05, 0.8, 0.6, 0.6, 0.6, 0.85, 1.3], font=14,
            row_h=0.42,
            bold_cells={(5, c) for c in range(8)},
            colors={(1, 7): BRICK, (3, 7): BRICK, (5, 7): GREEN},
            first_col_left=True)
        panel(s, MX, 4.95, 3.85, 1.35, "+$7,140",
              "CV-tuned: 216 offers, 79 of 80 churners caught",
              num_color=GREEN, accent=GREEN)
        panel(s, 4.75, 4.95, 3.85, 1.35, "\u2212$23,580",
              "the default 0.5 cutoff",
              num_color=BRICK, accent=BRICK)
        panel(s, 8.9, 4.95, 3.8, 1.35, "+$1,740",
              "over blanket offers, with 84 fewer offers and one missed "
              "churner")
        text(s, MX, 6.45, SW.inches - 2 * MX, 0.5,
             "Cuts anywhere from 0.04 to 0.15 earn $6.6k to $7.7k on this "
             "holdout. Quote the plateau, not the third decimal.",
             size=13, color=GRAY)
        footer(s, 3)

        # 11 · Importance
        s = new_slide()
        header(s, 3, "interpretation", "What drives churn")
        picture(s, "fig6_importance.png", MX, 1.75, 6.4, 4.9)
        bullets(s, [
            (0, "Contract 0.124 > tenure 0.082 > MonthlyCharges 0.035 ",
             "> InternetService 0.028 > OnlineSecurity 0.016 > "
             "TechSupport 0.013."),
            (0, "The EDA story survives adjustment: ",
             "contract type, fiber, and missing security or support add-ons "
             "each carry their own signal."),
            (0, "TotalCharges ranks low at 0.009 ",
             "because tenure \u00d7 MonthlyCharges already carries it."),
            (0, "tenure comes second, ",
             "which the official tutorial could not see: its assembler had "
             "dropped the column."),
        ], 7.4, 1.9, 5.25, 4.8, size=15.5, gap=11)
        footer(s, 3)

        # 12 · Sensitivity and limits
        s = new_slide()
        header(s, 4, "sensitivity and limits",
               "What the answer depends on")
        picture(s, "fig8_sensitivity.png", MX, 1.7, 7.3, 4.95)
        bullets(s, [
            (0, "13 scenarios: ",
             "offer $10 to $50, customer value $200 to $1000, save "
             "probability 0.1 to 0.5."),
            (0, "The cut barely moves: ",
             "Elkan's threshold stays inside [0.008, 0.192] in every "
             "scenario, far below 0.5."),
            (0, "The profit does: ",
             "\u2212$3,910 to +$21,090. At p_s = 0.1 it is \u2212$2,490, at "
             "p_s = 0.5 it is +$16,050, and break-even sits near 0.15. Only a "
             "pilot can measure p_s."),
            (0, "Three limits: ",
             "a uniform customer value, where real loss tracks tenure and "
             "charges; 300 holdout rows, where a few hundred dollars is "
             "noise; and a churn model, not an uplift model."),
        ], 8.1, 1.8, 4.65, 4.9, size=13.5, gap=9)
        footer(s, 4)

        # 13 · Takeaways
        s = new_slide(NAVY)
        text(s, MX, 0.75, SW.inches - 2 * MX, 0.35, "CONCLUSION", size=14,
             color=GOLD, bold=True)
        text(s, MX, 1.15, SW.inches - 2 * MX, 1.3,
             "The classifier produces calibrated probabilities; the threshold "
             "is a business decision", size=30, color=WHITE, bold=True)
        panel(s, MX, 2.75, 3.9, 1.75, "0.862 vs 0.807",
              "ROC-AUC, trained pipeline against the zero-shot LLM on 297 "
              "common IDs",
              bg=NAVY2, accent=GOLD, num_color=WHITE, lab_color=SKY,
              num_size=27)
        panel(s, 4.95, 2.75, 3.9, 1.75, "\u2212$23.6k \u2192 +$7.1k",
              "holdout profit, default 0.5 to the cost-optimal 0.0505; "
              "$1,740 above blanket offers",
              bg=NAVY2, accent=GOLD, num_color=WHITE, lab_color=SKY,
              num_size=24)
        panel(s, 9.0, 2.75, 3.7, 1.75, "0.012 apart",
              "Elkan's closed form and the CV-tuned threshold, which is what "
              "calibration buys",
              bg=NAVY2, accent=GOLD, num_color=WHITE, lab_color=SKY,
              num_size=27)
        text(s, MX, 4.95, SW.inches - 2 * MX, 1.1,
             "At its operating point the model is 54% accurate. Accuracy is "
             "not what the threshold is for, and the threshold is tuned on "
             "training data, never on the evaluation set.", size=18, color=SKY)

        # 14 · References
        s = new_slide()
        header(s, 4, "", "References")
        refs_left = [
            "[1]  blastchar. Telco Customer Churn. Kaggle dataset.",
            "[2]  IBM. Predict Customer Churn using Watson Machine Learning "
            "and Jupyter Notebooks on IBM Cloud Pak for Data. "
            "github.com/IBM/telco-customer-churn-on-icp4d",
            "[3]  scikit-learn developers. Post-tuning the decision threshold "
            "for cost-sensitive learning (example); Tuning the decision "
            "threshold for class prediction, User Guide \u00a73.3.",
            "[4]  C. Elkan. The Foundations of Cost-Sensitive Learning. "
            "IJCAI 2001, 973-978.",
            "[5]  J. Platt. Probabilistic Outputs for Support Vector Machines "
            "and Comparisons to Regularized Likelihood Methods. In Advances "
            "in Large Margin Classifiers, MIT Press, 1999.",
            "[6]  B. Zadrozny, C. Elkan. Transforming Classifier Scores into "
            "Accurate Multiclass Probability Estimates. KDD 2002.",
        ]
        refs_right = [
            "[7]  L. Breiman. Random Forests. Machine Learning 45(1), 2001.",
            "[8]  G. Ke et al. LightGBM: A Highly Efficient Gradient Boosting "
            "Decision Tree. NeurIPS 2017.",
            "[9]  F. Pedregosa et al. Scikit-learn: Machine Learning in "
            "Python. JMLR 12, 2011.",
            "[10]  A. Niculescu-Mizil, R. Caruana. Predicting Good "
            "Probabilities with Supervised Learning. ICML 2005.",
            "[11]  R. E. Barlow et al. Statistical Inference under Order "
            "Restrictions. Wiley, 1972.",
        ]
        for x, refs in ((MX, refs_left), (6.85, refs_right)):
            box = s.shapes.add_textbox(Inches(x), Inches(1.8), Inches(5.9),
                                       Inches(4.9))
            tf = box.text_frame
            tf.word_wrap = True
            for i, rtxt in enumerate(refs):
                p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
                p.space_after = Pt(12)
                r = p.add_run()
                r.text = rtxt
                r.font.size = Pt(13)
                r.font.name = "Calibri"
                r.font.color.rgb = INK
        footer(s, 4)

        # 15 · Q&A
        s = new_slide(NAVY)
        text(s, 1.0, 2.3, 11.33, 0.4, "THANK YOU", size=15, color=GOLD,
             bold=True, align=PP_ALIGN.CENTER)
        text(s, 1.0, 2.8, 11.33, 1.1, "Questions & Discussion", size=44,
             color=WHITE, bold=True, align=PP_ALIGN.CENTER)
        text(s, 1.0, 4.3, 11.33, 0.6,
             "Paper: report/paper.pdf   ·   Pipeline: churn_model.py   ·   "
             "Rebuilds from the raw CSV in about 3 minutes, seed 42",
             size=16, color=SKY, align=PP_ALIGN.CENTER)

        prs.save(OUT)
    print(f"wrote {OUT} with {PAGE} slides")


if __name__ == "__main__":
    build()
