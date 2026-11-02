#!/usr/bin/env python3
"""Build report/presentation.pptx (16:9, defense structure) from the paper.

Mirrors report/slides.html: 23 slides in four numbered parts: title,
outline, Part I-IV with section divider slides, content slides, references,
and a Q&A closer. Reuses the figure PNGs in report/figures/; equations are
re-rendered as transparent PNGs with matplotlib mathtext (python-pptx cannot
embed SVG).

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

PARTS = {1: "Part I · Introduction",
         2: "Part II · Data & Method",
         3: "Part III · Experiments & Results",
         4: "Part IV · Discussion & Conclusion"}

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
    kick = PARTS[part] + (" · " + topic if topic else "")
    text(s, MX, 0.34, SW.inches - 2 * MX, 0.32, kick.upper(), size=12.5,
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


def divider(numeral, part, title, items):
    s = new_slide(NAVY)
    text(s, 0.8, 2.2, 3.4, 2.8, numeral, size=130, color=GOLD, bold=True,
         align=PP_ALIGN.CENTER)
    text(s, 4.6, 2.0, 7.9, 0.35, f"PART {numeral} OF IV", size=13,
         color=STEEL, bold=True)
    text(s, 4.6, 2.4, 7.9, 0.9, title, size=38, color=WHITE, bold=True)
    box = s.shapes.add_textbox(Inches(4.6), Inches(3.5), Inches(7.9),
                               Inches(2.4))
    tf = box.text_frame
    tf.word_wrap = True
    first = True
    for it in items:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_after = Pt(8)
        r = p.add_run()
        r.text = "\u2014  " + it
        r.font.size = Pt(17)
        r.font.name = "Calibri"
        r.font.color.rgb = SKY
    text(s, 4.6, 6.3, 7.9, 0.35, PARTS[part].upper(), size=12, color=GOLD,
         bold=True)
    return s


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
             "Combining the official IBM tutorial with scikit-learn's "
             "cost-sensitive decision layer", size=19, color=SKY)
        text(s, 1.0, 4.45, 11.3, 0.4,
             "Kensima2   ·   September 2026", size=16, color=STEEL)

        # 2 · Outline
        s = new_slide()
        text(s, MX, 0.34, SW.inches - 2 * MX, 0.32, "OUTLINE", size=12.5,
             color=BRICK, bold=True)
        text(s, MX, 0.66, SW.inches - 2 * MX, 0.85,
             "Structure of this defense", size=29, color=NAVY, bold=True)
        agenda = [
            ("I", "Introduction",
             "Why accuracy is the wrong objective · approach: two public "
             "tutorials combined · contributions"),
            ("II", "Data & Method",
             "IBM Telco data & cleaning · exploratory analysis · pipeline · "
             "gain matrix & threshold theory · imbalance handling & "
             "calibration · threshold selection"),
            ("III", "Experiments & Results",
             "Discrimination vs the zero-shot LLM baseline · business "
             "operating points · profit analysis · feature importance · "
             "sensitivity"),
            ("IV", "Discussion & Conclusion",
             "Limitations · takeaways · references · Q&A"),
        ]
        y = 1.85
        line = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(MX), Inches(y),
                                  Inches(SW.inches - 2 * MX), Inches(0.022))
        line.fill.solid()
        line.fill.fore_color.rgb = NAVY
        line.line.fill.background()
        line.shadow.inherit = False
        for numeral, t, d in agenda:
            text(s, MX + 0.1, y + 0.16, 0.9, 0.7, numeral, size=32,
                 color=BRICK, bold=True)
            text(s, MX + 1.15, y + 0.14, 10.9, 0.45, t, size=22, color=NAVY,
                 bold=True)
            text(s, MX + 1.15, y + 0.62, 10.9, 0.6, d, size=14, color=GRAY)
            y += 1.22
            line = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(MX),
                                      Inches(y), Inches(SW.inches - 2 * MX),
                                      Inches(0.022))
            line.fill.solid()
            line.fill.fore_color.rgb = NAVY
            line.line.fill.background()
            line.shadow.inherit = False
        footer(s, 1)

        # 3 · Divider I
        divider("I", 1, "Introduction", [
            "The problem: accuracy is the wrong objective",
            "Approach: two public tutorials, one pipeline",
            "Contributions",
        ])

        # 4 · Problem
        s = new_slide()
        header(s, 1, "", "Accuracy is the wrong objective")
        bullets(s, [
            (0, "26.5% churn rate: ",
             "a majority-class classifier is 73.5% accurate and saves nobody."),
            (0, "Asymmetric economics: ",
             "a wasted retention offer costs $30; losing a customer costs ~$600."),
            (0, "The default 0.5 cutoff ignores both costs; ",
             "the operating point has to come from the cost matrix."),
            (0, "The project has four requirements: ",
             "handle imbalance, calibrate probabilities, interpret service "
             "subscriptions, and choose a business threshold."),
        ], MX, 1.75, 6.6, 4.9, size=18)
        picture(s, "fig1_class_balance.png", 7.6, 1.9, 5.1, 4.0,
                caption="1,869 churners / 7,043 customers")
        footer(s, 1)

        # 5 · Approach & contributions
        s = new_slide()
        header(s, 1, "", "Approach: two public tutorials, one pipeline")
        b1 = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(MX),
                                Inches(1.75), Inches(5.9), Inches(2.35))
        b1.fill.solid()
        b1.fill.fore_color.rgb = PANEL
        b1.line.fill.background()
        b1.shadow.inherit = False
        text(s, MX + 0.22, 1.95, 5.5, 0.6,
             [("IBM telco-customer-churn-on-icp4d: ", {"bold": True}),
              ("data handling", {"color": BRICK, "bold": True})], size=15.5,
             color=NAVY)
        text(s, MX + 0.22, 2.45, 5.5, 1.6,
             "Identifier removal, type coercion, imputation, a train/test "
             "split, and a random-forest baseline. We make two changes: zero "
             "imputation instead of the column mean, and tenure restored "
             "(the assembler omitted it).", size=13.5, color=GRAY)
        b2 = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(MX),
                                Inches(4.35), Inches(5.9), Inches(2.15))
        b2.fill.solid()
        b2.fill.fore_color.rgb = PANEL
        b2.line.fill.background()
        b2.shadow.inherit = False
        text(s, MX + 0.22, 4.55, 5.5, 0.6,
             [("scikit-learn cost-sensitive example: ", {"bold": True}),
              ("decision layer", {"color": BRICK, "bold": True})], size=15.5,
             color=NAVY)
        text(s, MX + 0.22, 5.05, 5.5, 1.4,
             "A gain-matrix scorer, cross-validated threshold tuning, and the Elkan "
             "(2001) closed form. We adapt it from German Credit to churn with a "
             "retention-offer cost matrix.", size=13.5, color=GRAY)
        bullets(s, [
            (0, "Evaluation: ",
             "every model-development decision is made on training CV; the fixed "
             "holdout is read once."),
            (0, "Policy baselines: ",
             "no intervention, intervention for everyone, and the "
             "default 0.5 cutoff."),
            (0, "Calibration and theory agree: ",
             "Elkan closed form lands 0.012 from the CV-tuned threshold."),
            (0, "Scenario library: ",
             "13 cost scenarios instead of a single point estimate."),
        ], 6.95, 1.85, 5.75, 4.8, size=15.5, gap=11)
        footer(s, 1)

        # 6 · Divider II
        divider("II", 2, "Data & Method", [
            "Data, cleaning rules, and exploratory analysis",
            "Pipeline and the evaluation protocol",
            "Gain matrix and the threshold rule",
            "Class weighting, calibration, threshold selection",
        ])

        # 7 · Data
        s = new_slide()
        header(s, 2, "", "IBM Telco: 7,043 customers, 19 features")
        bullets(s, [
            (0, "Cleaning (IBM tutorial, two fixes)", ""),
            (1, "customerID dropped; TotalCharges coerced. The 11 blanks "
                "all have tenure = 0.", ""),
            (1, "We impute 0 instead of the tutorial's column mean, because 0 is consistent with "
                "TotalCharges \u2248 tenure \u00d7 MonthlyCharges.", ""),
            (1, "tenure is kept. The tutorial's assembler omitted "
                "it; it is our second-most-important feature.", ""),
            (0, "Fixed holdout: ", "300 IDs (seed 42), shared with the "
             "zero-shot LLM baseline; 297 are scored in common. Training pool: 6,743."),
            (0, "The imputation choice barely matters: ", "mean and drop re-runs give holdout "
             "AUC 0.865 and 0.864, against 0.863."),
        ], MX, 1.7, 6.2, 5.1, size=16, gap=7)
        picture(s, "fig3_numeric.png", 7.15, 1.75, 5.55, 4.6,
                caption="Numeric distributions + TotalCharges redundancy "
                        "(11 imputed rows at origin)")
        footer(s, 2)

        # 8 · EDA
        s = new_slide()
        header(s, 2, "exploratory analysis",
               "Service subscriptions carry the churn signal")
        picture(s, "fig2_churn_by_service.png", 1.35, 1.55, 10.6, 3.5)
        panel(s, 0.75, 5.35, 3.8, 1.35, "42.7% vs 2.8%",
              "Month-to-month vs two-year contracts",
              num_color=BRICK, accent=BRICK)
        panel(s, 4.75, 5.35, 3.8, 1.35, "41.9%",
              "Fiber-optic customers; DSL 19.0%, no internet 7.4%",
              num_color=BRICK, accent=BRICK)
        panel(s, 8.75, 5.35, 3.8, 1.35, "\u2248 3\u00d7",
              "Customers without OnlineSecurity or TechSupport")
        footer(s, 2)

        # 9 · Pipeline
        s = new_slide()
        header(s, 2, "", "Pipeline and evaluation protocol")
        steps = [
            ("Data", "Drop ID, coerce and impute "
             "TotalCharges, keep tenure (IBM tutorial)"),
            ("Models", "HGB (sklearn example) and Random Forest (IBM), both "
             "class_weight='balanced'"),
            ("Calibration", "isotonic CalibratedClassifierCV, 5-fold"),
            ("Threshold", "TunedThresholdClassifierCV on business gain, "
             "training CV only"),
            ("Evaluation", "fixed 300-ID holdout, read once"),
        ]
        bw, gap = 2.28, 0.28
        x = MX
        for i, (t, d) in enumerate(steps):
            b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x),
                                   Inches(1.75), Inches(bw), Inches(1.5))
            b.fill.solid()
            b.fill.fore_color.rgb = PANEL
            b.line.fill.background()
            b.shadow.inherit = False
            strip = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x),
                                       Inches(1.75), Inches(bw), Inches(0.05))
            strip.fill.solid()
            strip.fill.fore_color.rgb = NAVY
            strip.line.fill.background()
            strip.shadow.inherit = False
            text(s, x + 0.1, 1.9, bw - 0.2, 0.35, t, size=14.5, color=NAVY,
                 bold=True)
            text(s, x + 0.1, 2.26, bw - 0.2, 0.95, d, size=11, color=GRAY)
            if i < 4:
                a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + bw),
                                       Inches(2.34), Inches(gap), Inches(0.32))
                a.fill.solid()
                a.fill.fore_color.rgb = BRICK
                a.line.fill.background()
                a.shadow.inherit = False
            x += bw + gap
        bullets(s, [
            (0, "Model selection by 5-fold CV on the training pool ",
             "(HGB 0.837 > RF 0.826); the holdout never selects anything."),
            (0, "Threshold likewise chosen on training data only; ",
             "the Elkan closed form is kept as an analytical cross-check."),
            (0, "Every number in Part III ",
             "comes from the single holdout pass."),
        ], MX, 3.65, SW.inches - 2 * MX, 3.1, size=17)
        footer(s, 2)

        # 10 · Gain matrix
        s = new_slide()
        header(s, 2, "threshold theory", "The gain matrix sets the rule")
        add_table(s, [
            ["", "no offer", "offer"],
            ["stays", "$0", "\u2212$30"],
            ["churns", "\u2212$600", "+$150"],
        ], MX, 1.85, 5.6, col_w=[1.3, 1, 1], font=17, row_h=0.52,
            colors={(1, 2): BRICK, (2, 1): BRICK, (2, 2): GREEN},
            first_col_left=True)
        text(s, MX, 3.55, 5.8, 0.8,
             "offer cost c = $30 · customer value v = $600 · save "
             "probability p\u209b = 0.3   (hypothetical; we sweep "
             "13 scenarios in Part III)", size=12.5, color=GRAY)
        warn_box(s, MX, 4.35, 5.8, 1.05,
                 "Offering is individually profitable on a true churner only "
                 "if p\u209b > c/v = 0.05.", size=13.5)
        eq(s, EQ_DECISION, 6.8, 1.8, 5.9, 1.0, fs=22)
        eq(s, EQ_ELKAN, 6.8, 3.05, 5.9, 1.05, fs=30)
        bullets(s, [
            (0, "Threshold rule on the calibrated probability: ",
             "intervene when the expected gain from offering is at least the gain from not offering."),
            (0, "Closed form (Elkan): t* = 0.0385. ",
             "It is valid only for calibrated probabilities, so calibration "
             "comes first."),
        ], 6.8, 4.35, 5.9, 2.4, size=15, gap=8)
        footer(s, 2)

        # 11 · Imbalance + calibration
        s = new_slide()
        header(s, 2, "requirements 1 & 2", "Handle imbalance, then calibrate")
        eq(s, EQ_WEIGHT, MX, 1.7, 5.6, 0.75, fs=26)
        bullets(s, [
            (0, "Class weighting ",
             "(uncalibrated HGB @ 0.5): churn recall 0.45 \u2192 0.74, "
             "balanced accuracy 0.684 \u2192 0.769, F1 0.537 \u2192 0.645; "
             "the cost is one accuracy point."),
        ], MX, 2.6, 5.6, 1.3, size=15, gap=6)
        eq(s, EQ_ISOTONIC, MX, 4.0, 5.6, 0.8, fs=22)
        bullets(s, [
            (0, "Isotonic calibration ",
             "(5-fold, out-of-fold): Brier 0.138 \u2192 0.133, ECE 0.089 "
             "\u2192 0.063."),
            (0, "The gain is small, and it comes at a cost: ",
             "the isotonic step function costs 0.007 AUC (0.870 \u2192 "
             "0.863). The payoff is a valid threshold interpretation, not a better Brier "
             "score."),
        ], MX, 4.9, 5.6, 1.9, size=15, gap=6)
        picture(s, "fig5_calibration.png", 6.7, 1.8, 6.0, 3.4,
                caption="Reliability on holdout: raw (class-weighted) vs "
                        "isotonic-calibrated")
        footer(s, 2)

        # 12 · Threshold selection
        s = new_slide()
        header(s, 2, "requirement 4",
               "Tuning the threshold on training data only")
        eq(s, EQ_TUNED, MX, 1.8, 5.9, 1.05, fs=24)
        bullets(s, [
            (0, "TunedThresholdClassifierCV: ",
             "5-fold stratified CV over the training pool, maximizing "
             "business profit; refit at the best threshold."),
            (0, "We report it next to the Elkan closed form; ",
             "a large gap between them suggests miscalibration."),
        ], MX, 3.1, 5.9, 3.0, size=16, gap=9)
        add_table(s, [
            ["Threshold source", "Value"],
            ["CV-tuned (deployed)", "0.0505"],
            ["Elkan closed form", "0.0385"],
            ["Default", "0.500"],
            ["Prefit on holdout (wrong)", "0.1437"],
        ], 7.0, 1.85, 5.7, col_w=[2.2, 1], font=15, row_h=0.5,
            bold_cells={(1, 0), (1, 1)},
            first_col_left=True)
        warn_box(s, 7.0, 4.55, 5.7, 1.9,
                 "Negative control: tuning on the evaluation set lands far "
                 "from both training-derived values and posts the highest "
                 "in-sample profit ($7,650) by exploiting holdout noise. "
                 "It has no claim to transfer. This demonstrates the scikit-learn example's "
                 "warning.", size=13)
        footer(s, 2)

        # 13 · Divider III
        divider("III", 3, "Experiments & Results", [
            "Discrimination vs the zero-shot LLM baseline",
            "Business operating points and profit analysis",
            "Feature importance: what drives churn",
            "Sensitivity to the cost assumptions",
        ])

        # 14 · Discrimination
        s = new_slide()
        header(s, 3, "discrimination",
               "The trained model beats the zero-shot LLM judge")
        picture(s, "fig4_roc.png", MX, 1.75, 5.3, 4.4,
                caption="297 common holdout IDs")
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
        text(s, 6.35, 5.15, 6.3, 1.3,
             "The recall exception is one customer out of 80 churners (0.0125), which is "
             "noise. LLM scores are underconfident (its F1 peaks at "
             "threshold 0.25); calibration is what makes 0.5 mean "
             "\u201c50% risk\u201d.", size=13, color=GRAY)
        footer(s, 3)

        # 15 · Operating points
        s = new_slide()
        header(s, 3, "business",
               "The cost matrix moves the threshold from 0.5 to 0.0505")
        add_table(s, [
            ["Policy", "Threshold", "Offers", "TP", "FP", "FN", "Recall",
             "Profit"],
            ["intervene-none", "—", "0", "0", "0", "80", "0.00",
             "\u2212$48,000"],
            ["intervene-all", "—", "300", "80", "220", "0", "1.00",
             "+$5,400"],
            ["default cutoff", "0.500", "44", "33", "11", "47", "0.41",
             "\u2212$23,580"],
            ["Elkan closed form", "0.0385", "228", "79", "149", "1", "0.99",
             "+$6,780"],
            ["CV-tuned (deployed)", "0.0505", "216", "79", "137", "1",
             "0.99", "+$7,140"],
            ["prefit on holdout (wrong)", "0.1437", "173", "78", "95", "2",
             "0.98", "(+$7,650)"],
        ], MX, 1.75, SW.inches - 2 * MX,
            col_w=[2.0, 1.05, 0.8, 0.6, 0.6, 0.6, 0.85, 1.3], font=14,
            row_h=0.45,
            bold_cells={(5, c) for c in range(8)},
            colors={(1, 7): BRICK, (3, 7): BRICK, (5, 7): GREEN},
            first_col_left=True)
        panel(s, MX, 5.15, 3.85, 1.45, "+$7,140",
              "CV-tuned: 216 offers, 79 of 80 churners caught",
              num_color=GREEN, accent=GREEN)
        panel(s, 4.75, 5.15, 3.85, 1.45, "\u2212$23,580",
              "the default 0.5 cutoff",
              num_color=BRICK, accent=BRICK)
        panel(s, 8.9, 5.15, 3.8, 1.45, "+$1,740",
              "targeting vs blanket offers: 83 fewer wasted offers and one "
              "missed churner")
        footer(s, 3)

        # 16 · Profit curve
        s = new_slide()
        header(s, 3, "business", "Profit vs threshold: a broad, low optimum")
        picture(s, "fig7_profit.png", MX, 1.75, 7.6, 4.9)
        bullets(s, [
            (0, "The plateau matters: ",
             "any threshold in [0.03, 0.15] earns $6,800–$7,650. The "
             "region transfers, not the third decimal."),
            (0, "Elkan \u2248 CV-tuned ",
             "(0.0385 vs 0.0505): the closed form works because the scores "
             "are calibrated."),
            (0, "Accuracy at the optimum is 0.54. ",
             "The cost matrix, not "
             "accuracy, picks the operating point."),
        ], 8.6, 1.9, 4.1, 4.8, size=15.5, gap=10)
        footer(s, 3)

        # 17 · Importance
        s = new_slide()
        header(s, 3, "interpretation", "What drives churn, per the model")
        picture(s, "fig6_importance.png", MX, 1.75, 6.4, 4.9)
        bullets(s, [
            (0, "Contract (0.124) > tenure (0.082) > MonthlyCharges (0.035)",
             " > InternetService (0.028) > OnlineSecurity (0.016) > "
             "TechSupport (0.013)."),
            (0, "The EDA service story survives adjustment: ",
             "contract type, fiber service, and missing security / "
             "tech-support add-ons carry distinct signal."),
            (0, "TotalCharges ranks low (0.009), ",
             "because it is redundant with tenure \u00d7 MonthlyCharges."),
            (0, "tenure is second, a fact the official IBM tutorial could not "
             "see", ", because its assembler omitted the column."),
        ], 7.4, 1.9, 5.25, 4.8, size=15.5, gap=10)
        footer(s, 3)

        # 18 · Sensitivity
        s = new_slide()
        header(s, 3, "sensitivity",
               "Cost assumptions: stable direction, sensitive size")
        picture(s, "fig8_sensitivity.png", MX, 1.7, 7.9, 4.95)
        bullets(s, [
            (0, "13-scenario library: ",
             "offer cost $10–50, churn value $200–1000, save probability "
             "0.1–0.5."),
            (0, "The direction is stable: ",
             "the optimal threshold is always in [0.008, 0.192], far below 0.5 in "
             "every scenario."),
            (0, "The magnitude is not: ",
             "profit spans \u2212$3,910 to +$21,090."),
            (0, "p\u209b matters: ",
             "the program breaks even only if the offer retains ~15% of targeted "
             "churners (0.1 \u2192 \u2212$2,490; 0.5 \u2192 +$16,050). Only "
             "a pilot can measure it."),
        ], 8.9, 1.85, 3.85, 4.9, size=14.5, gap=8)
        footer(s, 3)

        # 19 · Divider IV
        divider("IV", 4, "Discussion & Conclusion", [
            "Limitations",
            "Takeaways",
            "References · Q&A",
        ])

        # 20 · Limitations
        s = new_slide()
        header(s, 4, "", "Limitations")
        bullets(s, [
            (0, "The uniform cost matrix limits the method. ",
             "Real churn loss varies with tenure and monthly charges. With "
             "per-customer values the optimum is a customer-specific "
             "threshold, an interval rather than a point."),
            (0, "Calibration helps, at a cost: ",
             "the AUC drops by 0.007 for threshold validity. Uncalibrated scores "
             "with a \u201ctuned\u201d threshold mix "
             "miscalibration into the operating point."),
            (0, "The save probability is not measured, ",
             "so the conclusions are conditional: if a $30 offer retains "
             "\u227315% of targeted churners, targeted intervention earns "
             "~$24 per customer."),
            (0, "The holdout has 300 customers. ",
             "Differences of a few hundred dollars are within noise; the "
             "~$30,000 gap between default and optimal is not."),
            (0, "The model predicts churn, not uplift. ",
             "It scores who looks like past churners; offer effects enter "
             "only through the assumed p\u209b."),
        ], MX, 1.8, SW.inches - 2 * MX, 5.0, size=17.5, gap=13)
        footer(s, 4)

        # 21 · Takeaways
        s = new_slide(NAVY)
        text(s, MX, 0.75, SW.inches - 2 * MX, 0.35, "CONCLUSION", size=14,
             color=GOLD, bold=True)
        text(s, MX, 1.15, SW.inches - 2 * MX, 1.3,
             "The classifier produces calibrated probabilities; the threshold "
             "is a business decision", size=30, color=WHITE, bold=True)
        panel(s, MX, 2.75, 3.9, 1.75, "0.862 vs 0.807",
              "ROC-AUC, trained pipeline vs zero-shot LLM (297 common IDs)",
              bg=NAVY2, accent=GOLD, num_color=WHITE, lab_color=SKY,
              num_size=27)
        panel(s, 4.95, 2.75, 3.9, 1.75, "\u2212$23.6k \u2192 +$7.1k",
              "holdout profit, default 0.5 \u2192 cost-optimal 0.0505; "
              "beats intervene-all by $1,740",
              bg=NAVY2, accent=GOLD, num_color=WHITE, lab_color=SKY,
              num_size=24)
        panel(s, 9.0, 2.75, 3.7, 1.75, "0.012 apart",
              "Elkan closed form vs CV-tuned threshold: the payoff of "
              "calibration",
              bg=NAVY2, accent=GOLD, num_color=WHITE, lab_color=SKY,
              num_size=27)
        text(s, MX, 4.95, SW.inches - 2 * MX, 0.9,
             "A model can be 54% accurate and still be the profit-maximizing "
             "deployment. Tune the threshold on training data, not on "
             "the evaluation set.", size=18, color=SKY)

        # 22 · References
        s = new_slide()
        header(s, 4, "", "References")
        refs_left = [
            "[1]  blastchar. Telco Customer Churn. Kaggle dataset.",
            "[2]  IBM. Predict Customer Churn ... on IBM Cloud Pak for Data. "
            "github.com/IBM/telco-customer-churn-on-icp4d",
            "[3]  scikit-learn. Post-tuning the decision threshold for "
            "cost-sensitive learning (example); Tuning the decision "
            "threshold (User Guide §3.3).",
            "[4]  C. Elkan. The Foundations of Cost-Sensitive Learning. "
            "IJCAI 2001.",
            "[5]  J. Platt. Probabilistic Outputs for SVMs. 1999.",
            "[6]  B. Zadrozny, C. Elkan. Transforming Classifier Scores ... "
            "KDD 2002.",
        ]
        refs_right = [
            "[7]  L. Breiman. Random Forests. Machine Learning 45(1), 2001.",
            "[8]  G. Ke et al. LightGBM. NeurIPS 2017.",
            "[9]  F. Pedregosa et al. Scikit-learn: Machine Learning in "
            "Python. JMLR 12, 2011.",
            "[10]  A. Niculescu-Mizil, R. Caruana. Predicting Good "
            "Probabilities with Supervised Learning. ICML 2005.",
            "[11]  R. E. Barlow et al. Statistical Inference under Order "
            "Restrictions. Wiley, 1972.",
        ]
        box = s.shapes.add_textbox(Inches(MX), Inches(1.8), Inches(5.95),
                                   Inches(4.9))
        tf = box.text_frame
        tf.word_wrap = True
        for i, rtxt in enumerate(refs_left):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.space_after = Pt(11)
            r = p.add_run()
            r.text = rtxt
            r.font.size = Pt(13)
            r.font.name = "Calibri"
            r.font.color.rgb = INK
        box = s.shapes.add_textbox(Inches(6.85), Inches(1.8), Inches(5.85),
                                   Inches(4.9))
        tf = box.text_frame
        tf.word_wrap = True
        for i, rtxt in enumerate(refs_right):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.space_after = Pt(11)
            r = p.add_run()
            r.text = rtxt
            r.font.size = Pt(13)
            r.font.name = "Calibri"
            r.font.color.rgb = INK
        footer(s, 4)

        # 23 · Q&A
        s = new_slide(NAVY)
        text(s, 1.0, 2.3, 11.33, 0.4, "THANK YOU", size=15, color=GOLD,
             bold=True, align=PP_ALIGN.CENTER)
        text(s, 1.0, 2.8, 11.33, 1.1, "Questions & Discussion", size=44,
             color=WHITE, bold=True, align=PP_ALIGN.CENTER)
        text(s, 1.0, 4.3, 11.33, 0.6,
             "Paper: report/paper.pdf   ·   Pipeline: churn_model.py   ·   "
             "Reproducible from end to end (seed 42, ~3 min)", size=16,
             color=SKY, align=PP_ALIGN.CENTER)

        prs.save(OUT)
    print(f"wrote {OUT} with {PAGE} slides")


if __name__ == "__main__":
    build()
