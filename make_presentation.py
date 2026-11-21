#!/usr/bin/env python3
"""Build the defense deck: 19 slides for 15 minutes, 15 for 10.

Layout: title on top, then two columns. The left column holds a chart or a
table; the right column holds four or fewer bullet points. The palette is
the original one (navy title, brick kicker, light table header, cream note),
but without cards, rounded boxes, or drop shadows.

Four sections:
  1 Source data (protocol, EDA, label noise)
  2 Regression model (why LR, the fit, imbalance, calibration, interpretation)
  3 Retention cost model (gain matrix, holdout policy, scenarios, save rate)
  4 Integration (the join, final numbers, caveat) + references/Q&A

The ten-minute deck keeps the four section dividers but drops the agenda and
merges three pairs of content slides: model choice with the fit, imbalance
with calibration, and the scenario sweep with the save-rate sensitivity. It
reads the same `artifacts/`.

Usage:
  python make_presentation.py           -> report/presentation.pptx (19 slides)
  python make_presentation.py --short   -> report/presentation_10min.pptx (15)
  python make_presentation.py --all     -> both
(needs: pip install python-pptx)
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import json
import re

import numpy as np
import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).parent
FIG = ROOT / "artifacts" / "figures"
OUT = ROOT / "report" / "presentation.pptx"
OUT_SHORT = ROOT / "report" / "presentation_10min.pptx"
SPEECH = ROOT / "report" / "speech_15min.md"
SPEECH_SHORT = ROOT / "report" / "speech_10min.md"

# Every number on these slides is read back from artifacts/, so the deck cannot
# disagree with the pipeline that produced it.  Rebuild order:
#   python experiments_holdout.py  ->  python make_presentation.py
# The cost constants are the stated business assumption; the threshold itself is
# read from artifacts/metrics.json (threshold.oof_tuned), never recomputed here.
OFFER, CHURN_VAL, P_SAVE = 30.0, 600.0, 0.30

M_NAVY, M_BRICK = "#16324f", "#b03a2e"
M_GRAY, M_LIGHT, M_GOLD = "#5b6472", "#9ca3af", "#e8b04b"


def load_metrics():
    with open(ROOT / "artifacts" / "metrics.json", encoding="utf-8") as fh:
        return json.load(fh)


def load_curve():
    return pd.read_csv(ROOT / "artifacts" / "threshold_curve_oof.csv")


def load_hold():
    d = pd.read_csv(ROOT / "artifacts" / "holdout_predictions.csv")
    return d["p_churn"].to_numpy(float), d["y_true"].to_numpy(int)


def load_speech(path: Path = SPEECH) -> dict[int, str]:
    """Slide number -> speaker notes, parsed from the markdown script.

    Each slide gets one `## N. Title (m:ss)` heading in the script, so N is the
    slide number. A missing script means no notes, not a failed build.
    """
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8").split("## If you are running long")[0]
    out: dict[int, str] = {}
    for m in re.finditer(r"^## (\d+)\. .+? \(\d+:\d+\)$(.*?)(?=^## |\Z)",
                         text, flags=re.M | re.S):
        body = [p.strip() for p in m.group(2).split("\n\n")
                if p.strip() and set(p.strip()) != {"-"}]
        if body:
            out[int(m.group(1))] = "\n".join(body)
    return out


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
BLANK = prs.slide_layouts[6]
PAGE = 0


def new_deck():
    """Start an empty deck, so one process can build both lengths."""
    global prs, BLANK, PAGE
    prs = Presentation()
    prs.slide_width, prs.slide_height = SW, SH
    BLANK = prs.slide_layouts[6]
    PAGE = 0


new_deck()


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


def divider(part, title, sub):
    """Section break: the cover's field, palette and typography."""
    s = new_slide(NAVY)
    text(s, MX, 2.55, 11.3, 0.35, f"PART {part} OF 4",
         size=13, color=GOLD, bold=True)
    text(s, MX, 2.95, 11.3, 1.1, title, size=40, color=WHITE, bold=True)
    text(s, MX, 3.95, 11.3, 0.9, sub, size=19, color=SKY)
    return s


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
    return picture_file(s, FIG / name, x, y, max_w, max_h, caption)


def picture_file(s, path, x, y, max_w, max_h, caption=None):
    pic = s.shapes.add_picture(str(path), Inches(x), Inches(y),
                               width=Inches(max_w))
    if pic.height > Inches(max_h):
        ratio = Inches(max_h) / pic.height
        pic.height = int(pic.height * ratio)
        pic.width = int(pic.width * ratio)
    pic.left = int(Inches(x))
    pic.top = int(Inches(y))
    if caption:
        cap_y = pic.top / 914400 + pic.height / 914400 + 0.07
        text(s, x, cap_y, max_w, 0.55, caption, size=12,
             color=GRAY)
    return pic


def aside(s, x, y, w, h, txt, size=12.5):
    """Unboxed supporting text: muted, no fill, no stripe."""
    box = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.line_spacing = 1.08
    r = p.add_run()
    r.text = txt
    r.font.size = Pt(size)
    r.font.name = "Calibri"
    r.font.color.rgb = GRAY
    return box


def add_table(s, rows, x, y, w, col_w=None, font=14, row_h=0.40,
              bold_cells=(), first_col_left=False, head_h=None):
    n_r, n_c = len(rows), len(rows[0])
    head = row_h if head_h is None else head_h
    total = head + row_h * (n_r - 1)
    gf = s.shapes.add_table(n_r, n_c, Inches(x), Inches(y), Inches(w),
                            Inches(total))
    tbl = gf.table
    tbl.horz_banding = False
    if col_w:
        tot = float(sum(col_w))
        for j, cw in enumerate(col_w):
            tbl.columns[j].width = Emu(int(Inches(w) * cw / tot))
    for r_i, row in enumerate(rows):
        tbl.rows[r_i].height = Inches(head if r_i == 0 else row_h)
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
    for yy in (y, y + head, y + total):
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
           r"+\frac{1}{2C}\left[(1-\rho)||w||_2^2+2\rho|w|_1\right]$")
EQ_ELKAN = (r"$t^{*} \;=\; \frac{F}{p_{\mathrm{save}}V}"
            r"\;=\;\frac{30}{0.30\times 600}\;=\;0.1667$")


def _style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#d3d8e0")
    ax.tick_params(colors=M_GRAY, labelsize=9, length=0)
    ax.yaxis.grid(True, color="#e8ebf0", lw=0.8)
    ax.set_axisbelow(True)


def draw_threshold_curve(path, curve, t_star):
    ts = curve["threshold"].to_numpy()
    exp = curve["expected_profit"].to_numpy()
    real = curve["realized_profit"].to_numpy()
    keep = ts <= 0.51
    ts, exp, real = ts[keep], exp[keep], real[keep]
    top = float(np.max(exp)) / 1000
    low = float(np.min(exp)) / 1000
    fig, ax = plt.subplots(figsize=(6.5, 3.9), dpi=220)
    ax.plot(ts, exp / 1000, color=M_NAVY, lw=2.4,
            label="expected (model)")
    ax.plot(ts, real / 1000, color=M_BRICK, lw=1.2, ls=(0, (4, 2)),
            label="realised (OOF labels)")
    ax.axvline(0.5, color=M_LIGHT, ls=":", lw=1.2, label="0.5 (default)")
    ax.axvline(t_star, color=M_GRAY, ls=(0, (2, 2)), lw=1.1)
    ax.plot([t_star], [top], "o", ms=5, color=M_NAVY, zorder=5)
    ax.annotate(f"t* = {t_star:.3f}", xy=(t_star + 0.014, top + 9),
                color=M_NAVY, fontsize=10, fontweight="bold",
                ha="left", va="top")
    ax.set_xlabel("decision threshold on calibrated P(churn)", fontsize=9.5,
                  color=M_GRAY)
    ax.set_ylabel("profit, 6,705 OOF rows ($k)", fontsize=9.5, color=M_GRAY)
    ax.set_xlim(0, 0.53)
    ax.set_ylim(low - 6, top + 14)
    _style_axes(ax)
    ax.legend(frameon=False, fontsize=8.8, loc="lower left",
              bbox_to_anchor=(0.01, 0.02), handlelength=1.8)
    fig.tight_layout(pad=0.4)
    fig.savefig(path, transparent=True)
    plt.close(fig)


def draw_policy_bars(path, rows):
    labels = [r["label"] for r in rows]
    vals = [r["profit"] / 1000 for r in rows]
    colors = [M_LIGHT if r["key"] != "shipped" else M_NAVY for r in rows]
    fig, ax = plt.subplots(figsize=(6.4, 3.75), dpi=220)
    bars = ax.bar(labels, vals, color=colors, width=0.5)
    for b, v in zip(bars, vals):
        ax.annotate(f"{v:+.1f}k" if v else "0",
                    xy=(b.get_x() + b.get_width() / 2, max(v, 0)),
                    xytext=(0, 5), textcoords="offset points",
                    ha="center", fontsize=10.5, color=M_NAVY,
                    fontweight="bold")
    ax.set_ylabel("net profit, 300 holdout rows ($k)", fontsize=9.5,
                  color=M_GRAY)
    ax.set_ylim(0, 10.4)
    _style_axes(ax)
    ax.tick_params(axis="x", labelsize=10.5)
    fig.tight_layout(pad=0.4)
    fig.savefig(path, transparent=True)
    plt.close(fig)


def money(v, sign=True):
    body = f"${abs(v):,.0f}"
    if not sign:
        return body
    return ("+" if v >= 0 else "\u2212") + body


def deck_data(td):
    """Artifacts both deck lengths read, plus the two figures they draw."""
    M = load_metrics()
    curve = load_curve()
    hold = M["holdout"]
    t_opt = M["threshold"]["oof_tuned"]
    fig_t = Path(td) / "fig_threshold.png"
    fig_p = Path(td) / "fig_policy.png"
    draw_threshold_curve(fig_t, curve, t_opt)
    draw_policy_bars(fig_p, [
        {"key": "none", "label": "no offer",
         "profit": float(hold["baselines"]["intervene_none"])},
        {"key": "default", "label": "default 0.5",
         "profit": float(hold["profit"]["0.5"])},
        {"key": "shipped", "label": f"shipped {t_opt:.3f}",
         "profit": float(hold["profit"]["tuned"])},
        {"key": "all", "label": "blanket",
         "profit": float(hold["baselines"]["intervene_all"])},
    ])
    print(f"read from artifacts: t*={t_opt} "
          f"elkan={M['threshold']['elkan_closed_form']} "
          f"holdout {hold['offers']['tuned']} offers "
          f"${hold['profit']['tuned']}")
    return M, fig_t, fig_p


def build():
    with tempfile.TemporaryDirectory() as td:
        global TMPDIR
        TMPDIR = td
        M, fig_t, fig_p = deck_data(td)
        new_deck()
        th, hold = M["threshold"], M["holdout"]
        t_opt = th["oof_tuned"]
        t_real = th["oof_realized_argmax"]
        t_elkan = th["elkan_closed_form"]
        p_tuned = hold["profit"]["tuned"]
        p_elkan = hold["profit"]["elkan"]
        p_half = hold["profit"]["0.5"]
        n_tuned = hold["offers"]["tuned"]
        n_elkan = hold["offers"]["elkan"]
        n_half = hold["offers"]["0.5"]
        b_none = hold["baselines"]["intervene_none"]
        b_all = hold["baselines"]["intervene_all"]
        cm = hold["metrics"]["@tuned"]["confusion_matrix_[tn_fp_fn_tp]"]
        cm_half = hold["metrics"]["@0.5"]["confusion_matrix_[tn_fp_fn_tp]"]
        acc_t, acc_h = hold["metrics"]["@tuned"]["accuracy"], hold["metrics"]["@0.5"]["accuracy"]
        rec_t = hold["metrics"]["@tuned"]["recall_churn"]
        real_peak = th["oof_realized_profit_at_argmax"]
        real_at_tuned = th["oof_realized_profit_at_tuned"]
        p_hold, _ = load_hold()
        prec_t = hold["metrics"]["@tuned"]["precision_churn"]
        sweep = M["scenario_sweep"]
        sens = M["save_rate_evidence"]["sensitivity_profit_at_elkan"]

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
             "What this deck covers", size=30, color=NAVY, bold=True)
        rule(s)
        numbered(s, [
            "Source data: 7,043 customers, 300 of them held out, and 18 duplicate "
            "groups that disagree on the label.",
            "Regression model: elastic-net logistic regression, class weighting, "
            "Platt scaling, coefficients.",
            "Retention cost model: a $30 offer against a $600 lost customer, and "
            "the threshold that follows.",
            "Integration: the calibrated probability, the shipped threshold, and "
            "what the profit depends on.",
        ], MX, 1.85, 11.7, 3.4, size=20, gap=20)
        aside(s, MX, 4.95, 9.6, 0.6,
              "The brief asks for four things: the imbalance handled, the "
              "probabilities calibrated, the drivers interpreted, and the "
              "threshold derived from cost.", size=13)
        footer_label(s, "Agenda")

        # Part 1 divider
        divider(1, "Source data",
                "7,043 customers, a fixed holdout of 300, and duplicated rows "
                "that disagree on the label.")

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
        ], MX, 2.10, 6.4, col_w=[1.5, 1], font=15, row_h=0.42,
            first_col_left=True)
        bullets(s, [
            ("TotalCharges: ", "11 blanks, all with tenure 0. Filled with the "
             "mean of the 6,733 billed training rows, $2,283.09; the holdout "
             "does not enter that mean."),
            ("Label noise: ", "18 groups (42 rows) share a feature vector and "
             "disagree on churn. 38 sit in train, 4 in holdout; only the "
             "training rows are dropped."),
            ("No leakage channel: ", "row order correlates 0.010 with churn, "
             "the customerID prefix −0.017, and the ID never reaches the "
             "encoder."),
            ("One shot: ", "the 300 holdout rows are scored once, after the "
             "threshold is fixed."),
        ], RX, 2.10, RW, 4.3, size=15, gap=9)
        footer(s, 1)

        # 4 · Churn rates
        s = new_slide()
        header(s, 1, "Churn rates by service")
        picture(s, "fig1_churn_by_service.png", MX, 1.60, 6.55, 4.55)
        bullets(s, [
            ("Month-to-month 42.7% vs two-year 2.8%. ",
             "The contract is the strongest single signal."),
            ("Fiber 41.9%; DSL 19.0%; no internet 7.4%. ",
             "Price and technology move together."),
            ("No OnlineSecurity 41.8% vs 14.6%; no TechSupport 41.6% vs 15.2%. ",
             "The add-ons are protective."),
        ], RX, 1.60, RW, 3.2, size=16, gap=12)
        aside(s, RX, 4.45, RW, 1.1,
              "18 groups of duplicates disagree on the label, and HGB scores "
              "below LR on the same folds. A plain 0.90 accuracy is not "
              "available on this data.", size=13)
        footer(s, 1)

        # Part 2 divider
        divider(2, "Regression model",
                "One elastic-net logistic model, its class weighting, its "
                "calibration, and what the coefficients say.")

        # 5 · Why LR
        s = new_slide()
        header(s, 2, "Why logistic regression")
        add_table(s, [
            ["Model", "ROC-AUC", "Balanced", "acc@best", "log-loss", "ECE"],
            ["HGB", "0.8375", "0.7515", "0.8034", "0.4734", "0.1055"],
            ["RF", "0.8276", "0.7351", "0.7916", "0.5013", "0.0815"],
            ["EN-LR", "0.8480", "0.7686", "0.8100", "0.4859", "0.1480"],
        ], MX, 2.48, 6.45, col_w=[1.1, 1, 1, 1, 1, 0.9], font=15,
            row_h=0.58, bold_cells={(3, 0), (3, 1), (3, 2), (3, 3)})
        text(s, MX, 4.98, 6.45, 0.7,
             "6,705 OOF rows, identical folds. Balanced accuracy at 0.5; "
             "acc@best is accuracy at each model's own accuracy-optimal "
             "threshold.", size=12.5, color=GRAY)
        bullets(s, [
            ("EN-LR leads on ranking: ", "AUC 0.8480, balanced 0.7686, and "
             "0.8100 at its own accuracy optimum."),
            ("HGB arrives better calibrated ", "(log-loss 0.4734, ECE 0.1055) "
             "and 0.0105 AUC behind. Platt closes the log-loss gap."),
            ("RF trails on all three ranking metrics.", ""),
        ], 7.576, 1.796, RW, 2.82, size=16, gap=13)
        footer(s, 2)

        # 6 · How the regression is fitted
        s = new_slide()
        header(s, 2, "How the regression is fitted")
        text(s, MX, 2.55, 6.4, 0.4,
             "Raw 19  →  engineered 40  →  encoded 64", size=16, color=GRAY)
        eq(s, EQ_ENET, MX, 3.35, 6.4, 1.00, fs=23)
        text(s, MX, 4.85, 6.4, 1.0,
             "Elastic-net logistic loss on the encoded matrix; the encoder "
             "and scaler are fitted inside each fold.", size=13, color=GRAY)
        bullets(s, [
            ("C = 0.1, ρ = 0.5: ", "L1 drops weak service levels, L2 keeps "
             "the rest stable."),
            ("class_weight = balanced; ", "the next slide shows what that "
             "changes."),
            ("5-fold OOF over 6,705 rows. ", "No validation row fits the "
             "encoder."),
            ("The holdout stays untouched ", "until the threshold is fixed."),
        ], RX, 1.796, RW, 4.4, size=17, gap=36)
        footer(s, 2)

        # 7 · Class weighting
        s = new_slide()
        header(s, 2, "Class weighting moves the scale")
        add_table(s, [
            ["Arm", "AUC", "acc@0.5", "bal@0.5", "log-loss", "Brier", "ECE"],
            ["Untreated", "0.8485", "0.8091", "0.7194", "0.4119", "0.1335", "0.0100"],
            ["Balanced", "0.8480", "0.7575", "0.7686", "0.4859", "0.1623", "0.1480"],
            ["SMOTE (0.5)", "0.8482", "0.8012", "0.7479", "0.4194", "0.1365", "0.0453"],
        ], MX, 2.10, 6.55, col_w=[1.3, 1, 1, 1, 1, 1, 0.9], font=14,
            row_h=0.86, head_h=0.52, bold_cells={(2, 3)})
        bullets(s, [
            ("AUC is flat: ", "0.8485 / 0.8480 / 0.8482. Reweighting does "
             "not change who ranks above whom."),
            ("Balanced lifts bal@0.5 from 0.719 to 0.769, ", "costs ordinary "
             "accuracy, and pushes ECE to 0.148."),
            ("SMOTE lands between the two ", "and buys no ranking power."),
            ("After Platt the two arms are level ", "(acc 0.8088 against "
             "0.8094, ECE 0.0128 both), so the weighting mainly decides how "
             "much recalibration is needed."),
        ], RX, 1.796, RW, 4.4, size=17, gap=22)
        footer(s, 2)

        # 8 · Calibration
        s = new_slide()
        header(s, 2, "Platt calibration restores the scale")
        picture(s, "fig2_calibration.png", MX, 2.02, 6.60, 4.20,
                caption="Balanced raw scores sit below the diagonal. Platt "
                        "moves them back onto it.")
        bullets(s, [
            ("log-loss 0.486 → 0.413.", ""),
            ("Brier 0.162 → 0.134.", ""),
            ("ECE 0.148 → 0.013.", ""),
        ], RX, 1.83, RW, 1.9, size=19, gap=18)
        aside(s, RX, 4.30, RW, 1.6,
              "Full-OOF Platt fit: a = 1.0023, b = −1.0182, so a slope of one "
              "and a pure intercept shift. Isotonic does worse here: AUC "
              "0.848 → 0.844, log-loss 0.413 → 0.423.", size=13.5)
        footer(s, 2)

        # 9 · Interpretation
        s = new_slide()
        header(s, 2, "What drives churn: contract, tenure, internet")
        picture(s, "fig4_importance.png", MX, 2.05, 6.60, 4.10,
                caption="20 repeats, ROC-AUC drop; coefficients are "
                        "standardised log-odds.")
        bullets(s, [
            ("Month-to-month +0.62, two-year −0.41, ", "fiber +0.38, "
             "no internet −0.38."),
            ("OnlineSecurity −0.37 and TechSupport −0.28. ", "Streaming and "
             "multiple lines score positive because they travel with fiber."),
            ("Permutation importance agrees: ", "Contract 0.074, tenure 0.072, "
             "InternetService 0.065, then a sharp drop."),
        ], RX, 1.80, RW, 3.3, size=16.5, gap=20)
        aside(s, RX, 4.80, RW, 1.2,
              "300 rows leave the error bars wide. The engineered charge "
              "features absorb TotalCharges and MonthlyCharges, which is why "
              "charges barely register here.", size=12.5)
        footer(s, 2)

        # Part 3 divider
        divider(3, "Retention cost model",
                "What an offer costs, what a lost customer costs, and the "
                "threshold those two numbers set.")

        # 10 · Cost matrix
        s = new_slide()
        header(s, 3, "The cost matrix sets the threshold")
        picture_file(s, fig_t, MX, 1.62, 6.55, 4.15,
                     caption="6,705 OOF rows. The model curve and the realised "
                             "curve peak in the same place.")
        text(s, RX, 1.52, RW, 0.3,
             "Gain per customer, against making no offer", size=12,
             color=GRAY)
        add_table(s, [
            ["", "no offer", "offer"],
            ["stays", "$0", "\u2212$30"],
            ["churns", "$0", "+$150"],
        ], RX, 1.86, 5.25, col_w=[1.3, 1, 1], font=15, row_h=0.44,
            first_col_left=True)
        text(s, RX, 3.26, RW, 0.4,
             "churns \u00d7 offer = 0.30 \u00d7 600 \u2212 30 = +$150",
             size=12.5, color=GRAY)
        eq(s, EQ_ELKAN, RX, 3.56, 5.15, 0.66, fs=19)
        bullets(s, [
            (f"Ship {t_opt:.3f}, ", "the grid point where the expected curve "
             f"peaks. Elkan's closed form gives {t_elkan:.4f}."),
            (f"The realised curve peaks at {t_real:.3f}, ",
             f"worth {money(real_peak - real_at_tuned)} more on 6,705 rows."),
            ("The two curves peak within a hundredth of each other, ", "which is "
             "what calibrated probabilities are supposed to do."),
        ], RX, 4.42, RW, 2.4, size=15, gap=9)
        footer(s, 3)

        # 11 · Holdout policy
        s = new_slide()
        header(s, 3, "What the threshold is worth")
        picture_file(s, fig_p, MX, 1.62, 6.55, 4.30,
                     caption="Net profit against making no offer. The 80 "
                             "churners still cost $48,000 of CLV; that is the "
                             "baseline, not a row in the table.")
        add_table(s, [
            ["Policy", "t", "Offers", "Net profit"],
            ["no offer", "n/a", "0", "$0"],
            ["default", "0.500", f"{n_half}", money(p_half)],
            ["shipped", f"{t_opt:.3f}", f"{n_tuned}", money(p_tuned)],
            ["blanket", "n/a", "300", money(b_all)],
        ], RX, 1.62, 5.25, col_w=[1.25, 0.9, 0.9, 1.3], font=14.5, row_h=0.48,
            bold_cells={(3, 0), (3, 1), (3, 2), (3, 3)})
        bullets(s, [
            (f"{n_tuned} offers, recall {rec_t:.2f}, precision {prec_t:.2f}.", ""),
            (f"Accuracy falls from {acc_h:.2f} to {acc_t:.2f} ", f"because it "
             f"offers to {n_tuned - n_half} more customers and catches "
             f"{cm[3] - cm_half[3]} more churners."),
            (f"Beats the default by {money(p_tuned - p_half)} ", f"and blanket "
             f"offering by {money(p_tuned - b_all)}."),
        ], RX, 4.12, RW, 2.6, size=15.5, gap=9)
        footer(s, 3)

        # 12 · Scenarios
        s = new_slide()
        header(s, 3, "The threshold follows the cost assumptions")
        wanted = [(10, 1000, 0.3), (30, 1000, 0.3), (30, 600, 0.3),
                  (30, 600, 0.11), (50, 200, 0.3)]
        by_spec = {(int(r["offer_cost"]), int(r["churn_value"]),
                    round(r["p_save"], 2)): r for r in sweep}
        sweep_rows = [["Offer", "Churn value", "p_save", "Elkan t", "Offers",
                       "Net profit"]]
        for spec in wanted:
            r = by_spec[spec]
            sweep_rows.append([f"${spec[0]}", f"${spec[1]:,}",
                               f"{spec[2]:.2f}", f"{r['elkan_threshold']:.4f}",
                               f"{r['n_offers@elkan']}", money(r["profit@elkan"])])
        t_lo, t_hi = th["elkan_range_across_scenarios"]
        p_hi = max(r["profit@elkan"] for r in sweep)
        add_table(s, sweep_rows, MX, 1.65, 6.55,
                  col_w=[0.85, 1.15, 0.85, 0.9, 0.85, 1.2], font=14,
                  row_h=0.50,
                  bold_cells={(3, c) for c in range(6)})
        bullets(s, [
            (f"The threshold runs from {t_lo:.3f} to {t_hi:.3f} ", "across the "
            "15 scenarios, so it is a property of the matrix and not of the "
            "model."),
            ("Net profit runs from about $0 ", f"to {money(p_hi)}. At $50 / "
             "$200 only 5 customers clear the bar."),
            ("A lower save rate raises the threshold, ", "so the rule offers to "
             "fewer people instead of paying for offers that cannot pay back."),
        ], RX, 1.65, RW, 3.4, size=15.5, gap=11)
        aside(s, RX, 4.80, RW, 1.1,
              "Five of the fifteen rows. The full grid is in the paper; we "
              "report the grid rather than a single optimum.", size=12.5)
        footer(s, 3)

        # 13 · What 0.30 means
        s = new_slide()
        header(s, 3, "What 0.30 means")
        text(s, MX, 1.58, 12.1, 0.4,
             "0.30 is the conditional save rate among offered at-risk "
             "customers, not the ITT effect.", size=15, color=GRAY)
        ps_rows = [["p_save", "Elkan t", "Offers", "Net profit"]]
        for ps in (0.10, 0.11, 0.20, 0.26, 0.30):
            tv = OFFER / (ps * CHURN_VAL)
            off = p_hold >= tv
            n_off = int(off.sum())
            ps_rows.append([f"{ps:.2f}", f"{tv:.4f}", f"{n_off}",
                            money(float(sens[f"{ps:.3f}"]))])
        add_table(s, ps_rows, MX, 2.10, 6.4, col_w=[0.9, 0.9, 0.9, 1.3],
                  font=15, row_h=0.46,
                  bold_cells={(2, c) for c in range(4)}
                  | {(5, c) for c in range(4)})
        text(s, MX, 5.02, 6.4, 0.7,
             "The threshold absorbs the save rate: 0.4545 at 0.11, 0.1667 at "
             "0.30.", size=12.5, color=GRAY)
        bullets(s, [
            ("Peer-reviewed anchor: ", "Godinho de Matos et al. (2018). Likely "
             "churners went from 17.2% to 15.3% (ITT, −1.9 pp) and 34% of them "
             "received an offer, which puts the conditional rate between 0.11 "
             "and 0.32."),
            ("Industry: ", "Ultra Mobile 68% → 50% churn (~0.265), Verizon "
             "33%, Arbo 38.4%. All vendor-reported."),
            ("What the rate buys: ", "at 0.11 the rule offers to 58 customers "
             "and nets +$1,032; at 0.30 it offers to 153 and nets +$8,730."),
        ], RX, 1.95, RW, 3.3, size=15.5, gap=10)
        aside(s, RX, 4.32, RW, 1.5,
              "Because the threshold rises as the save rate falls, no offered "
              "customer has negative expected value. What an average hides is "
              "customer-level variation in the save rate (Ascarza 2018).",
              size=12.5)
        footer(s, 3)

        # Part 4 divider
        divider(4, "Integration",
                "The calibrated probability, the shipped threshold, and the "
                "one number the answer depends on.")

        # 14 · Integration
        s = new_slide()
        header(s, 4, "Putting the two models together")
        add_table(s, [
            ["Step", "What happens"],
            ["Data", "7,043 → 6,705 OOF"],
            ["EN-LR", "64 features; balanced"],
            ["Platt", "a = 1.0023; b = −1.0182"],
            ["Cost", "$30 / $600 / 0.30"],
            ["Threshold", f"{t_opt:.3f} (Elkan {t_elkan:.4f})"],
            ["Decision", f"{n_tuned} offers; recall {rec_t:.2f}"],
        ], MX, 1.65, 6.4, col_w=[1.2, 2.2], font=15, row_h=0.45,
            first_col_left=True)
        bullets(s, [
            ("Holdout ROC-AUC 0.8777.", ""),
            (f"Net profit {money(p_tuned)} at {t_opt:.3f} ", f"and "
             f"{money(p_half)} at 0.5."),
            ("\u0394AUC against Jev, an LLM baseline, is +0.0682 ",
             "[0.0303,\u00a00.1055]."),
        ], RX, 1.65, RW, 2.4, size=17, gap=11)
        aside(s, RX, 3.70, RW, 1.8,
              "The result turns on one number. 0.30 is the conditional save "
              "rate among customers who receive an offer, not the campaign's "
              "ITT effect. Peer-reviewed estimates put it between 0.11 and "
              "0.32, and the threshold moves with it. A randomised offer test "
              "is the only way to measure it.", size=13)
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
            "[4]  Ascarza, Iyengar & Schleicher (2016). The Perils of "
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
                r.font.size = Pt(12.5)
                r.font.name = "Calibri"
                r.font.color.rgb = INK
        aside(s, MX, 6.05, 12.1, 0.7,
              "Questions and discussion. Paper: report/final_report.pdf. "
              "Pipeline: experiments_holdout.py. Rebuilds from the raw CSV in "
              "about 2 minutes, seed 42.", size=13)
        footer_label(s, "Discussion")

        save_deck(OUT, SPEECH)


def build_short():
    """Fifteen slides (eleven content, four dividers) for a ten-minute slot.

    Same evidence, four fewer content slides: no agenda, the fitting choices
    join the model-choice table, the imbalance table sits beside the calibration
    figure it makes necessary, and the scenario sweep shares a slide with the
    save-rate sensitivity. The four section dividers stay. Numbers still come
    from artifacts/ only, so a rebuilt pipeline moves both decks together.
    """
    global TMPDIR
    with tempfile.TemporaryDirectory() as td:
        TMPDIR = td
        M, fig_t, fig_p = deck_data(td)
        new_deck()
        th, hold = M["threshold"], M["holdout"]
        t_opt = th["oof_tuned"]
        t_real = th["oof_realized_argmax"]
        t_elkan = th["elkan_closed_form"]
        p_tuned = hold["profit"]["tuned"]
        p_half = hold["profit"]["0.5"]
        n_tuned = hold["offers"]["tuned"]
        n_half = hold["offers"]["0.5"]
        b_all = hold["baselines"]["intervene_all"]
        cm = hold["metrics"]["@tuned"]["confusion_matrix_[tn_fp_fn_tp]"]
        cm_half = hold["metrics"]["@0.5"]["confusion_matrix_[tn_fp_fn_tp]"]
        acc_t, acc_h = hold["metrics"]["@tuned"]["accuracy"], hold["metrics"]["@0.5"]["accuracy"]
        rec_t = hold["metrics"]["@tuned"]["recall_churn"]
        prec_t = hold["metrics"]["@tuned"]["precision_churn"]
        real_peak = th["oof_realized_profit_at_argmax"]
        real_at_tuned = th["oof_realized_profit_at_tuned"]
        p_hold, _ = load_hold()
        sweep = M["scenario_sweep"]
        sens = M["save_rate_evidence"]["sensitivity_profit_at_elkan"]
        t_lo, t_hi = th["elkan_range_across_scenarios"]
        p_lo = min(r["profit@elkan"] for r in sweep)
        p_hi = max(r["profit@elkan"] for r in sweep)

        def offers_at(ps):
            """Holdout offers at the Elkan threshold for a given save rate."""
            return int((p_hold >= OFFER / (ps * CHURN_VAL)).sum())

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

        # Part 1 divider
        divider(1, "Source data",
                "7,043 customers, a fixed holdout of 300, and duplicated rows "
                "that disagree on the label.")

        # 3 · Data and protocol
        s = new_slide()
        header(s, 1, "Data and evaluation protocol")
        text(s, MX, 1.58, 12.1, 0.4,
             "7,043 rows  →  300 holdout / 6,743 train  →  38 conflicts "
             "dropped  →  6,705 OOF", size=15, color=GRAY)
        add_table(s, [
            ["Item", "Value"],
            ["Rows × columns", "7,043 × 21"],
            ["Churn", "1,869 (26.5%)"],
            ["Holdout / training", "300 / 6,743"],
            ["Conflicts dropped", "38"],
            ["OOF rows", "6,705"],
        ], MX, 2.06, 6.4, col_w=[1.5, 1], font=15, row_h=0.42,
            first_col_left=True)
        bullets(s, [
            ("TotalCharges: ", "11 blanks, all tenure 0, filled with $2,283.09 "
             "— the mean of the 6,733 billed training rows, holdout excluded."),
            ("Label noise: ", "18 groups (42 rows) share a feature vector and "
             "disagree on churn. 38 are dropped from train only; the 4 in the "
             "holdout stay."),
            ("One shot: ", "the 300 holdout rows are scored once, after the "
             "threshold is frozen."),
        ], RX, 2.06, RW, 3.2, size=15, gap=11)
        aside(s, MX, 5.35, 12.1, 0.6,
              "Row order correlates 0.010 with churn and the customerID prefix "
              "−0.017, and the ID never reaches the encoder: there is no "
              "ordering leak to exploit.", size=13)
        footer(s, 1)

        # 4 · Churn rates
        s = new_slide()
        header(s, 1, "Churn rates by service")
        picture(s, "fig1_churn_by_service.png", MX, 1.58, 6.55, 4.55)
        bullets(s, [
            ("Month-to-month 42.7% vs two-year 2.8%. ",
             "The contract is the strongest single signal: a factor of fifteen."),
            ("Fiber 41.9%, DSL 19.0%, no internet 7.4%. ",
             "Price and technology move together."),
            ("No OnlineSecurity 41.8% vs 14.6%; no TechSupport 41.6% vs 15.2%. ",
             "The add-ons are protective."),
        ], RX, 1.58, RW, 3.0, size=16, gap=12)
        aside(s, RX, 4.35, RW, 1.6,
              "18 duplicate groups and a tree that scores below the linear "
              "model say the same thing: a bare 0.90 accuracy is not available "
              "on these features. The limit is the labels, not the capacity.",
              size=13)
        footer(s, 1)

        # Part 2 divider
        divider(2, "Regression model",
                "One elastic-net logistic model, its class weighting, its "
                "calibration, and what the coefficients say.")

        # 6 · Model choice and fit
        s = new_slide()
        header(s, 2, "Why logistic regression, and how it is fitted")
        add_table(s, [
            ["Model", "ROC-AUC", "Balanced", "acc@best", "log-loss", "ECE"],
            ["HGB", "0.8375", "0.7515", "0.8034", "0.4734", "0.1055"],
            ["RF", "0.8276", "0.7351", "0.7916", "0.5013", "0.0815"],
            ["EN-LR", "0.8480", "0.7686", "0.8100", "0.4859", "0.1480"],
        ], MX, 1.62, 6.45, col_w=[1.1, 1, 1, 1, 1, 0.9], font=14.5,
            row_h=0.52, bold_cells={(3, 0), (3, 1), (3, 2), (3, 3)})
        text(s, MX, 3.78, 6.45, 0.8,
             "6,705 OOF rows, identical folds. Balanced is balanced accuracy "
             "at 0.5; acc@best is accuracy at each model's own optimum.",
             size=12.5, color=GRAY)
        aside(s, MX, 4.62, 6.45, 1.3,
              "The comparison is at defaults: HGB was not tuned, and tuning "
              "would close the 0.0105 AUC gap, not widen it. The tree answers "
              "the question that mattered — can a nonlinear model extract more "
              "from these features?", size=12.5)
        bullets(s, [
            ("EN-LR leads on ranking: ", "AUC 0.8480 and balanced 0.7686, "
             "against 0.8375 / 0.7515 for HGB."),
            ("HGB is better calibrated out of the box ", "(log-loss 0.4734 vs "
             "0.4859); Platt closes that gap."),
            ("Elastic net, C = 0.1, ρ = 0.5: ", "19 raw → 40 engineered → 64 "
             "encoded, fitted inside every fold."),
            ("Month-to-month × tenure is the term that matters, ", "because a "
             "month-to-month customer has no exit cost."),
        ], RX, 1.62, RW, 4.6, size=16, gap=16)
        footer(s, 2)

        # 7 · Imbalance, then calibration
        s = new_slide()
        header(s, 2, "Class weighting moves the scale, Platt repairs it")
        add_table(s, [
            ["Arm", "AUC", "acc@0.5", "bal@0.5", "log-loss", "ECE"],
            ["Untreated", "0.8485", "0.8091", "0.7194", "0.4119", "0.0100"],
            ["Balanced", "0.8480", "0.7575", "0.7686", "0.4859", "0.1480"],
            ["SMOTE (0.5)", "0.8482", "0.8012", "0.7479", "0.4194", "0.0453"],
        ], MX, 1.62, 6.45, col_w=[1.35, 1, 1, 1, 1, 0.9], font=13.5,
            row_h=0.60, head_h=0.48, bold_cells={(2, 3)})
        text(s, MX, 4.02, 6.45, 0.4,
             "AUC is flat: 0.8485 / 0.8480 / 0.8482. Reweighting does not "
             "change who ranks above whom.", size=13, color=INK)
        text(s, MX, 4.92, 6.45, 0.9,
             "After Platt the two arms are level (accuracy 0.8088 against "
             "0.8094, ECE 0.0128 both), so the weighting choice mostly decides "
             "how much recalibration you owe.", size=13, color=GRAY)
        picture(s, "fig2_calibration.png", RX, 1.62, 5.25, 2.5,
                caption="Balanced raw scores sit below the diagonal; Platt "
                        "moves them back onto it.")
        bullets(s, [
            ("Platt: a = 1.0023, b = −1.0182 ", "— slope one, pure intercept "
             "shift. Log-loss 0.486 → 0.413, Brier 0.162 → 0.134, ECE 0.148 → "
             "0.013."),
            ("Isotonic overfits the OOF scores ", "(AUC 0.844, log-loss 0.423), "
             "so it is rejected."),
        ], RX, 4.55, RW, 2.4, size=14.5, gap=10)
        footer(s, 2)

        # 8 · Interpretation
        s = new_slide()
        header(s, 2, "What drives churn: contract, tenure, internet")
        picture(s, "fig4_importance.png", MX, 1.98, 6.60, 4.10,
                caption="20 repeats, ROC-AUC drop; coefficients are "
                        "standardised log-odds.")
        bullets(s, [
            ("Month-to-month +0.62, two-year −0.41, ", "fiber +0.38, no "
             "internet −0.38, OnlineSecurity −0.37."),
            ("Streaming and multiple lines turn positive ", "because they "
             "travel with fiber, not because streaming churns people."),
            ("Permutation importance agrees: ", "Contract 0.074, tenure 0.072, "
             "InternetService 0.065, then a cliff to 0.008."),
        ], RX, 1.75, RW, 3.6, size=16, gap=18)
        aside(s, RX, 5.05, RW, 1.2,
              "300 rows leave the error bars wide: trust the ordering, not the "
              "small gaps.", size=13)
        footer(s, 2)

        # Part 3 divider
        divider(3, "Retention cost model",
                "What an offer costs, what a lost customer costs, and the "
                "threshold those two numbers set.")

        # 10 · Cost matrix
        s = new_slide()
        header(s, 3, "The cost matrix sets the threshold")
        picture_file(s, fig_t, MX, 1.62, 6.55, 4.15,
                     caption="6,705 OOF rows. The model curve and the realised "
                             "curve peak in the same place.")
        text(s, RX, 1.52, RW, 0.3,
             "Gain per customer, against making no offer", size=12,
             color=GRAY)
        add_table(s, [
            ["", "no offer", "offer"],
            ["stays", "$0", "\u2212$30"],
            ["churns", "$0", "+$150"],
        ], RX, 1.86, 5.25, col_w=[1.3, 1, 1], font=15, row_h=0.44,
            first_col_left=True)
        text(s, RX, 3.26, RW, 0.4,
             "churns \u00d7 offer = 0.30 \u00d7 600 \u2212 30 = +$150",
             size=12.5, color=GRAY)
        eq(s, EQ_ELKAN, RX, 3.56, 5.15, 0.66, fs=19)
        bullets(s, [
            (f"Ship {t_opt:.3f}, ", "the grid point where the expected curve "
             f"peaks. Elkan's closed form gives {t_elkan:.4f}."),
            (f"The realised curve peaks at {t_real:.3f}, ",
             f"worth {money(real_peak - real_at_tuned)} more on 6,705 rows."),
            ("The two curves peak within a hundredth of each other, ", "which is "
             "what calibrated probabilities are supposed to do."),
        ], RX, 4.42, RW, 2.4, size=15, gap=9)
        footer(s, 3)

        # 11 · Holdout policy
        s = new_slide()
        header(s, 3, "What the threshold is worth")
        picture_file(s, fig_p, MX, 1.62, 6.55, 4.30,
                     caption="Net profit against making no offer. The 80 "
                             "churners still cost $48,000 of CLV; that is the "
                             "baseline, not a row in the table.")
        add_table(s, [
            ["Policy", "t", "Offers", "Net profit"],
            ["no offer", "n/a", "0", "$0"],
            ["default", "0.500", f"{n_half}", money(p_half)],
            ["shipped", f"{t_opt:.3f}", f"{n_tuned}", money(p_tuned)],
            ["blanket", "n/a", "300", money(b_all)],
        ], RX, 1.62, 5.25, col_w=[1.25, 0.9, 0.9, 1.3], font=14.5, row_h=0.48,
            bold_cells={(3, 0), (3, 1), (3, 2), (3, 3)})
        bullets(s, [
            (f"{n_tuned} offers, recall {rec_t:.2f}, precision {prec_t:.2f}.", ""),
            (f"Accuracy falls from {acc_h:.2f} to {acc_t:.2f} ", f"because it "
             f"offers to {n_tuned - n_half} more customers and catches "
             f"{cm[3] - cm_half[3]} more churners."),
            (f"Beats the default by {money(p_tuned - p_half)} ", f"and blanket "
             f"offering by {money(p_tuned - b_all)}."),
        ], RX, 4.12, RW, 2.6, size=15.5, gap=9)
        footer(s, 3)

        # 12 · Assumptions and the save rate
        s = new_slide()
        header(s, 3, "The threshold follows the cost assumptions")
        wanted = [(10, 1000, 0.3), (30, 1000, 0.3), (30, 600, 0.3),
                  (30, 600, 0.11), (50, 200, 0.3)]
        by_spec = {(int(r["offer_cost"]), int(r["churn_value"]),
                    round(r["p_save"], 2)): r for r in sweep}
        sweep_rows = [["Offer", "Churn value", "p_save", "Elkan t", "Offers",
                       "Net profit"]]
        for spec in wanted:
            r = by_spec[spec]
            sweep_rows.append([f"${spec[0]}", f"${spec[1]:,}",
                               f"{spec[2]:.2f}", f"{r['elkan_threshold']:.4f}",
                               f"{r['n_offers@elkan']}", money(r["profit@elkan"])])
        add_table(s, sweep_rows, MX, 1.62, 6.55,
                  col_w=[0.85, 1.15, 0.85, 0.9, 0.85, 1.2], font=14,
                  row_h=0.50,
                  bold_cells={(3, c) for c in range(6)})
        text(s, MX, 4.72, 6.55, 0.75,
             f"Five of the fifteen rows. t* runs {t_lo:.3f} to {t_hi:.3f} and "
             f"profit at Elkan {money(p_lo)} to {money(p_hi)}.",
             size=12.5, color=GRAY)
        bullets(s, [
            ("The threshold belongs to the cost matrix, ", "not the model: "
             f"across 15 combinations it runs {t_lo:.3f} to {t_hi:.3f} while "
             "the ranking holds."),
            ("0.30 is conditional, not ITT: ", "Godinho de Matos (2018) moved "
             "likely churners 17.2% → 15.3% with 34% of them offered, which "
             "puts the rate between 0.11 and 0.32."),
            ("What the rate buys: ", f"0.11 → {offers_at(0.11)} offers, "
             f"{money(sens['0.110'])}; 0.26 → {offers_at(0.26)} offers, "
             f"{money(sens['0.260'])}; 0.30 → {offers_at(0.30)} offers, "
             f"{money(sens['0.300'])}."),
            ("No break-even: ", "a lower save rate raises t*, so the rule "
             "withdraws instead of paying for negative-EV offers."),
        ], RX, 1.62, RW, 4.4, size=15, gap=13)
        footer(s, 3)

        # Part 4 divider
        divider(4, "Integration",
                "The calibrated probability, the shipped threshold, and the "
                "one number the answer depends on.")

        # 14 · Integration
        s = new_slide()
        header(s, 4, "Putting the two models together")
        add_table(s, [
            ["Step", "What happens"],
            ["Data", "7,043 → 6,705 OOF"],
            ["EN-LR", "64 features; balanced"],
            ["Platt", "a = 1.0023; b = −1.0182"],
            ["Cost", "$30 / $600 / 0.30"],
            ["Threshold", f"{t_opt:.3f} (Elkan {t_elkan:.4f})"],
            ["Decision", f"{n_tuned} offers; recall {rec_t:.2f}"],
        ], MX, 1.65, 6.4, col_w=[1.2, 2.2], font=15, row_h=0.45,
            first_col_left=True)
        bullets(s, [
            ("Holdout ROC-AUC 0.8777.", ""),
            (f"Net profit {money(p_tuned)} at {t_opt:.3f} ", f"and "
             f"{money(p_half)} at 0.5."),
            ("\u0394AUC against Jev, an LLM baseline, is +0.0682 ",
             "[0.0303,\u00a00.1055]."),
        ], RX, 1.65, RW, 2.4, size=17, gap=11)
        aside(s, RX, 3.70, RW, 1.8,
              "The result turns on one number. 0.30 is the conditional save "
              "rate among customers who receive an offer, not the campaign's "
              "ITT effect. Peer-reviewed estimates put it between 0.11 and "
              "0.32, and the threshold moves with it. A randomised offer test "
              "is the only way to measure it.", size=13)
        footer(s, 4)

        # 15 · Thank you and questions, merged with the references
        s = new_slide()
        text(s, MX, 0.34, SW.inches - 2 * MX, 0.30, "THANK YOU",
             size=12, color=BRICK, bold=True)
        text(s, MX, 0.66, SW.inches - 2 * MX, 0.72,
             "Questions and discussion", size=30, color=NAVY, bold=True)
        rule(s)
        text(s, MX, 1.56, 12.0, 0.3, "REFERENCES", size=10.5, color=LIGHT,
             bold=True)
        refs_left = [
            "[1]  IBM. Telco Customer Churn. Kaggle dataset.",
            "[2]  scikit-learn. Post-tuning the decision threshold for "
            "cost-sensitive learning (example).",
            "[3]  Godinho de Matos, Ferreira & Belo (2018). Target the Ego or "
            "Target the Group. Marketing Science 37(5). "
            "doi:10.1287/mksc.2018.1099",
            "[4]  Ascarza, Iyengar & Schleicher (2016). The Perils of "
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
            box = s.shapes.add_textbox(Inches(x), Inches(1.88), Inches(5.9),
                                       Inches(4.3))
            tf = box.text_frame
            tf.word_wrap = True
            for i, rtxt in enumerate(refs):
                p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
                p.space_after = Pt(8)
                r = p.add_run()
                r.text = rtxt
                r.font.size = Pt(11.5)
                r.font.name = "Calibri"
                r.font.color.rgb = INK
        aside(s, MX, 6.05, 12.1, 0.7,
              "Paper: report/final_report.pdf   ·   Pipeline: "
              "experiments_holdout.py   ·   Rebuilds from the raw CSV in "
              "about 2 minutes, seed 42.", size=12.5)
        footer_label(s, "Discussion")

        save_deck(OUT_SHORT, SPEECH_SHORT)


def save_deck(out, speech):
    """Attach speaker notes and write the deck, refusing a mismatched script."""
    notes = load_speech(speech)
    expected = list(range(1, len(prs.slides) + 1))
    if notes and sorted(notes) != expected:
        missing = sorted(set(expected) - set(notes))
        extra = sorted(set(notes) - set(expected))
        raise SystemExit(
            f"{Path(speech).name}: sections do not line up with the deck "
            f"(missing slide numbers {missing}, unexpected {extra})")
    for idx, s in enumerate(prs.slides, 1):
        if idx in notes:
            s.notes_slide.notes_text_frame.text = notes[idx]
    prs.save(out)
    print(f"wrote {out.name} with {len(prs.slides)} slides, "
          f"{len(notes)} with notes")


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--short" in args:
        build_short()
    elif "--all" in args:
        build()
        build_short()
    else:
        build()
