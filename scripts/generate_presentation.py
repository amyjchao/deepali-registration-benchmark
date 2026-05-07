#!/usr/bin/env python3
"""
generate_presentation.py
────────────────────────
Generates the kickoff presentation as a 16:9 PowerPoint (.pptx) file.
No external images or data files are required at runtime.

Usage
-----
    python scripts/generate_presentation.py
    python scripts/generate_presentation.py --output docs/kickoff_presentation.pptx

Requirements
------------
    pip install python-pptx
"""

import argparse
from pathlib import Path

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE as MSO
from pptx.oxml.ns import qn
from lxml import etree


# ── Colour palette ─────────────────────────────────────────────────────────────
BLUE       = RGBColor(0x2C, 0x5F, 0x8A)  # brand blue  #2c5f8a
BLUE_DARK  = RGBColor(0x1A, 0x4A, 0x72)  # darker variant for accent panels
BLUE_PALE  = RGBColor(0xD6, 0xE8, 0xF8)  # callout box / highlight background
DONE_BG    = RGBColor(0xD4, 0xED, 0xDA)  # timeline: done rows
PROG_BG    = RGBColor(0xFF, 0xF0, 0xCC)  # timeline: in-progress rows
WHITE      = RGBColor(0xFF, 0xFF, 0xFF)
DARK       = RGBColor(0x1E, 0x1E, 0x2E)  # near-black body text
GRAY       = RGBColor(0x60, 0x60, 0x72)  # secondary text / footer
LGRAY      = RGBColor(0xF2, 0xF4, 0xF8)  # mono-box background
T_ODD      = RGBColor(0xFF, 0xFF, 0xFF)  # table odd row
T_EVN      = RGBColor(0xEE, 0xF5, 0xFD)  # table even row

FONT  = "Calibri"
MONO  = "Consolas"

# ── Slide geometry (16:9 widescreen) ───────────────────────────────────────────
SW, SH  = Inches(13.333), Inches(7.5)
HDR_H   = Inches(0.88)                   # header bar height
ML      = Inches(0.60)                   # left margin
CW      = SW - Inches(1.20)             # usable content width ≈ 12.133"
CT      = HDR_H + Inches(0.18)          # content top ≈ 1.06"
FOOT_Y  = SH - Inches(0.33)
FOOT_H  = Inches(0.28)


# ─────────────────────────── low-level helpers ─────────────────────────────────

def blank_slide(prs):
    """Return a new blank slide (layout index 6)."""
    return prs.slides.add_slide(prs.slide_layouts[6])


def _no_border(shape):
    """Remove the border line from an autoshape via XML."""
    spPr = shape._element.spPr
    for ln in list(spPr.findall(qn("a:ln"))):
        spPr.remove(ln)
    ln_elem = etree.SubElement(spPr, qn("a:ln"))
    etree.SubElement(ln_elem, qn("a:noFill"))


def add_rect(slide, l, t, w, h, fill,
             border=None, border_pt=0.75):
    """Add a filled rectangle; omit border by default."""
    sp = slide.shapes.add_shape(MSO.RECTANGLE, l, t, w, h)
    sp.fill.solid()
    sp.fill.fore_color.rgb = fill
    if border:
        sp.line.color.rgb = border
        sp.line.width = Pt(border_pt)
    else:
        _no_border(sp)
    return sp


def add_tb(slide, text, l, t, w, h, *,
           size=15, bold=False, italic=False,
           color=DARK, align=PP_ALIGN.LEFT,
           wrap=True, font=None):
    """Add a single-paragraph text box."""
    box = slide.shapes.add_textbox(l, t, w, h)
    tf  = box.text_frame
    tf.word_wrap = wrap
    p   = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name  = font or FONT
    run.font.size  = Pt(size)
    run.font.bold  = bold
    run.font.italic = italic
    run.font.color.rgb = color
    return box


def _set_cell_bg(cell, rgb):
    """Set table-cell background fill via XML."""
    tc   = cell._tc
    tcPr = tc.get_or_add_tcPr()
    for sf in list(tcPr.findall(qn("a:solidFill"))):
        tcPr.remove(sf)
    sf  = etree.SubElement(tcPr, qn("a:solidFill"))
    clr = etree.SubElement(sf,  qn("a:srgbClr"))
    clr.set("val", str(rgb))


def _set_cell_text(cell, text, bold=False,
                   size=11, fg=DARK,
                   align=PP_ALIGN.LEFT):
    cell.text = ""
    p = cell.text_frame.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name  = FONT
    run.font.size  = Pt(size)
    run.font.bold  = bold
    run.font.color.rgb = fg


def add_table(slide, data, col_widths, l, t, w,
              row_h=Inches(0.42), row_bgs=None):
    """
    Build a styled table.
    data[0]    = header row (blue background, white bold text).
    row_bgs    = list of RGBColor or None for each *data* row (index 0 = first
                 non-header row); None → default alternating white / light-blue.
    """
    R, C = len(data), len(data[0])
    tbl_shape = slide.shapes.add_table(R, C, l, t, w, row_h * R)
    tbl = tbl_shape.table

    for c, cw in enumerate(col_widths):
        tbl.columns[c].width = cw
    for r in range(R):
        tbl.rows[r].height = row_h

    for r in range(R):
        is_hdr = (r == 0)
        for c in range(C):
            cell = tbl.cell(r, c)
            if is_hdr:
                bg, fg, bold = BLUE, WHITE, True
            else:
                di = r - 1  # index into row_bgs
                if row_bgs and di < len(row_bgs) and row_bgs[di] is not None:
                    bg = row_bgs[di]
                else:
                    bg = T_ODD if r % 2 == 1 else T_EVN
                fg, bold = DARK, False
            _set_cell_bg(cell, bg)
            _set_cell_text(cell, data[r][c], bold=bold, size=11, fg=fg)

    return tbl


def add_callout(slide, lines: list[tuple], l, t, w, h):
    """
    Callout box with light-blue background and a solid-blue left accent bar.
    lines = list of (text, size, bold, color, space_before_pt)
    """
    add_rect(slide, l, t, w, h, BLUE_PALE)
    add_rect(slide, l, t, Inches(0.07), h, BLUE)
    box = slide.shapes.add_textbox(
        l + Inches(0.15), t + Inches(0.10),
        w - Inches(0.22), h - Inches(0.20),
    )
    tf = box.text_frame
    tf.word_wrap = True
    first = True
    for text, size, bold, color, sp_before in lines:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.alignment = PP_ALIGN.LEFT
        if sp_before:
            p.space_before = Pt(sp_before)
        run = p.add_run()
        run.text = text
        run.font.name  = FONT
        run.font.size  = Pt(size)
        run.font.bold  = bold
        run.font.color.rgb = color


def add_header(slide, title: str):
    """Blue header bar with white bold title text."""
    add_rect(slide, 0, 0, SW, HDR_H, BLUE)
    add_tb(slide, title, ML, Inches(0.12), CW, HDR_H - Inches(0.10),
           size=25, bold=True, color=WHITE, wrap=False)


def add_notes(slide, text: str):
    """Add presenter notes to a slide."""
    notes_slide = slide.notes_slide
    tf = notes_slide.notes_text_frame
    tf.text = text


def add_footer(slide, text: str = "Guided Research  ·  March 2026"):
    add_tb(slide, text, ML, FOOT_Y, CW, FOOT_H,
           size=9, italic=True, color=GRAY, align=PP_ALIGN.RIGHT)


# ─────────────────────────── slide builders ────────────────────────────────────

def slide_title(prs):
    sl = blank_slide(prs)

    # Full dark-blue background
    add_rect(sl, 0, 0, SW, SH, BLUE)
    # Right-side darker accent panel
    add_rect(sl, SW * 0.72, 0, SW * 0.28, SH, BLUE_DARK)
    # Thin horizontal rule under the title
    add_rect(sl, ML, Inches(3.40), CW * 0.65, Inches(0.04), WHITE)

    # Main title (two lines)
    add_tb(sl, "Baselines for Learning-Based",
           ML, Inches(1.55), CW * 0.68, Inches(0.85),
           size=40, bold=True, color=WHITE)
    add_tb(sl, "Brain & Vertebra Registration",
           ML, Inches(2.35), CW * 0.68, Inches(0.85),
           size=40, bold=True, color=WHITE)

    # Sub-heading
    add_tb(sl, "Guided Research — Kickoff",
           ML, Inches(3.60), CW * 0.68, Inches(0.55),
           size=22, color=BLUE_PALE)

    # Author block
    add_tb(sl, "Your Name",
           ML, Inches(5.10), Inches(6.5), Inches(0.42),
           size=16, bold=True, color=WHITE)
    add_tb(sl, "Supervisor: [Supervisor Name]",
           ML, Inches(5.57), Inches(6.5), Inches(0.42),
           size=15, color=BLUE_PALE)
    add_tb(sl, "March 2026",
           ML, Inches(6.03), Inches(6.5), Inches(0.38),
           size=14, italic=True, color=BLUE_PALE)

    add_notes(sl,
        "Good morning, everyone. I'm [Your Name], and this is the kickoff for my guided "
        "research project. The topic is benchmarking classical and learning-based deep "
        "learning models for medical image registration, applied to two domains: brain MRI "
        "and vertebra CT. I'll give you a quick overview of the problem, the methods I'm "
        "comparing, how I'm evaluating them, and where I currently stand."
    )


def slide_why(prs):
    sl = blank_slide(prs)
    add_header(sl, "Why Does Image Registration Matter?")

    # Goal sentence
    add_tb(sl,
           "Goal: Spatially align two medical images so that corresponding anatomical "
           "structures overlap.",
           ML, CT, CW, Inches(0.46), size=16)

    # Mono diagram box
    add_rect(sl, ML, CT + Inches(0.56), CW, Inches(0.60), LGRAY)
    add_tb(sl,
           "  Moving image  ──[Registration]──►  Aligned to Fixed image\n"
           "    (subject A)                              (atlas / subject B)",
           ML + Inches(0.15), CT + Inches(0.62), CW - Inches(0.30), Inches(0.52),
           size=13, color=DARK, wrap=False, font=MONO)

    # Applications
    add_tb(sl, "Applications:",
           ML, CT + Inches(1.32), CW, Inches(0.38), size=15, bold=True)
    add_tb(sl,
           "  •  Brain: align scans across subjects → atlas construction, "
           "population-level morphological studies",
           ML + Inches(0.10), CT + Inches(1.72), CW, Inches(0.40), size=14)
    add_tb(sl,
           "  •  Spine: track vertebra structure across time points → "
           "disease progression monitoring",
           ML + Inches(0.10), CT + Inches(2.12), CW, Inches(0.40), size=14)

    # Comparison table
    add_tb(sl, "The tension:",
           ML, CT + Inches(2.68), CW, Inches(0.38), size=15, bold=True)

    data = [
        ["Approach",              "Accuracy",        "Speed",             "Scalability"],
        ["Classical (iterative)", "✓ High",           "✗ Minutes / pair",  "✗ Hard to scale"],
        ["Deep Learning",         "✓ Competitive",    "✓ Milliseconds",    "✓ Single forward pass"],
    ]
    col_w = [Inches(3.00), Inches(2.70), Inches(3.20), Inches(3.23)]
    add_table(sl, data, col_w, ML, CT + Inches(3.10), CW,
              row_h=Inches(0.50), row_bgs=[None, None])

    add_footer(sl)
    add_notes(sl,
        "So, what is image registration? At its core, it's the task of spatially aligning "
        "two medical images — a moving image and a fixed image — so that corresponding "
        "anatomical structures overlap. You can think of it as asking: given a scan of "
        "patient A and a scan of patient B, how do I warp A onto B so that the same brain "
        "region maps to the same location in both?\n\n"
        "This matters for a lot of clinical and research workflows. In brain imaging, it "
        "lets you align scans from different subjects into a common atlas space, which is "
        "essential for any kind of group analysis. In spine imaging, you can use it to "
        "track how vertebral structures change over time in a single patient.\n\n"
        "Now there's a fundamental trade-off. Classical methods — like B-spline free-form "
        "deformation — can be very accurate, but they optimize each image pair from scratch. "
        "That can take minutes per pair, and when you have thousands of subjects, that "
        "doesn't scale. Deep learning methods flip this around: you train a network once, "
        "and at inference time you get a deformation in a single forward pass — milliseconds "
        "instead of minutes. The question is whether you pay a price in accuracy, and by how much."
    )


def slide_goal(prs):
    sl = blank_slide(prs)
    add_header(sl, "Research Goal")

    # Opening statement
    add_tb(sl,
           "Create a set of standardized, reproducible baselines for learning-based "
           "deformable image registration on brain and vertebra imaging data.",
           ML, CT, CW, Inches(0.80), size=17)

    # Core research question callout
    add_callout(sl, [
        ("Core research question:",           13, True,  GRAY, 0),
        ("How do different architectures, training strategies, and loss functions "
         "compare under a unified evaluation protocol?",
         15, False, DARK, 5),
    ], ML, CT + Inches(1.00), CW, Inches(1.28))

    # Hypothesis
    add_tb(sl, "Specific hypothesis under test:",
           ML, CT + Inches(2.50), CW, Inches(0.40), size=15, bold=True)
    add_callout(sl, [
        ("Do stationary velocity field (SVF) methods achieve the reported "
         "~3–4% Dice improvement over displacement-field-based methods?",
         15, False, DARK, 0),
    ], ML, CT + Inches(2.95), CW, Inches(0.88))

    # Framework note
    add_tb(sl,
           "Framework:  hf-deepali 0.6.5  —  PyTorch-based differentiable image "
           "registration toolkit providing both classical and learning-based building blocks.",
           ML, CT + Inches(4.05), CW, Inches(0.55),
           size=13, italic=False, color=GRAY)

    add_footer(sl)
    add_notes(sl,
        "That brings us to the goal of this project. I want to create a set of "
        "standardized, reproducible baseline implementations — so that when someone "
        "proposes a new registration method, there's a fair benchmark to compare against. "
        "Currently, papers use different datasets, different preprocessing pipelines, and "
        "different evaluation setups, which makes comparison very hard.\n\n"
        "The specific hypothesis I'm testing comes from the classical registration "
        "literature. Ashburner showed that diffeomorphic registration with stationary "
        "velocity fields — SVFs — achieves about 3 to 4 percent higher Dice scores over "
        "standard displacement-field methods. I want to check whether this holds when you "
        "bring that comparison into a modern unified framework alongside deep learning methods.\n\n"
        "All eight methods are implemented within hf-deepali, a PyTorch-based registration "
        "library, so they share the same underlying infrastructure."
    )


def slide_methods(prs):
    sl = blank_slide(prs)
    add_header(sl, "Methods & Datasets")

    add_tb(sl, "8 methods benchmarked:",
           ML, CT, CW, Inches(0.38), size=15, bold=True)

    data = [
        ["Type",       "Method",            "Key idea"],
        ["Classical",  "FFD",               "B-spline free-form deformation, coarse-to-fine pyramid"],
        ["Classical",  "SVF",               "Diffeomorphic, scaling-and-squaring (fold-free guarantee)"],
        ["DL",         "VoxelMorph",        "3-D U-Net → velocity field, scaling-and-squaring integration"],
        ["DL",         "VoxelMorph++",      "VoxelMorph warm-start + test-time instance optimization"],
        ["DL",         "CycleMorph",        "Dual U-Nets with cycle-consistency loss"],
        ["DL",         "SynthMorph",        "Same U-Net; trained exclusively on synthetic label maps"],
        ["DL",         "TransMorph",        "Swin Transformer encoder + CNN decoder"],
        ["DL",         "DeepAli U-Net",     "Deeper 5-layer U-Net within the Deepali framework (2024)"],
    ]
    col_w = [Inches(1.55), Inches(2.50), Inches(8.08)]
    add_table(sl, data, col_w, ML, CT + Inches(0.44), CW, row_h=Inches(0.38))

    # Datasets
    add_tb(sl, "Datasets:",
           ML, CT + Inches(4.05), CW, Inches(0.38), size=15, bold=True)
    add_tb(sl,
           "  Brain   —  IXI-T2:      578 volumes  ·  160³ voxels @ 1 mm isotropic  ·  "
           "T2-weighted MRI  ·  preprocessed ✓",
           ML, CT + Inches(4.46), CW, Inches(0.40), size=14)
    add_tb(sl,
           "  Vertebra —  VerSe2020:  Spine CT  ·  96×96×128 @ 1 mm  ·  "
           "vertebra instance segmentations  ·  preprocessing script ready ✓",
           ML, CT + Inches(4.86), CW, Inches(0.40), size=14)

    add_footer(sl)
    add_notes(sl,
        "Here are the eight methods I'm comparing. Two are classical iterative methods: "
        "FFD, which uses B-spline control points in a coarse-to-fine pyramid, and SVF, "
        "which is the diffeomorphic counterpart using stationary velocity fields.\n\n"
        "The six deep learning methods cover a range of architectural ideas. VoxelMorph is "
        "the foundational 3D U-Net approach. VoxelMorph++ adds a test-time refinement step "
        "on top of that — it takes the network's prediction as a warm start and then runs a "
        "short optimization per test pair to refine it. CycleMorph uses two networks in "
        "parallel with a cycle-consistency loss. SynthMorph trains on synthetic label maps "
        "only, making it robust to intensity variations. TransMorph replaces the "
        "convolutional encoder with a Swin Transformer to capture long-range dependencies. "
        "And DeepAli U-Net is a recent deeper variant designed for this framework.\n\n"
        "For datasets: the brain experiments use IXI-T2 — 578 T2-weighted MRI volumes at "
        "160-cubed voxels, 1 millimetre isotropic. For vertebra, I'll use VerSe2020 — "
        "CT scans with vertebra instance segmentations — preprocessing script is ready."
    )


def slide_eval(prs):
    sl = blank_slide(prs)
    add_header(sl, "Evaluation Framework")

    # Interface callout
    add_callout(sl, [
        ("All methods share a unified RegistrationMethod interface → "
         "fair, reproducible, apple-to-apple comparisons.",
         15, False, DARK, 0),
    ], ML, CT, CW, Inches(0.72))

    add_tb(sl, "Evaluation metrics:",
           ML, CT + Inches(0.88), CW, Inches(0.40), size=15, bold=True)

    data = [
        ["Metric",                        "What it measures"],
        ["Dice Similarity Coefficient",   "Label overlap between fixed and registered anatomy  (↑ better)"],
        ["Target Registration Error",     "Mean landmark distance in mm  (↓ better)"],
        ["Jacobian Determinant",          "Deformation smoothness; % of voxels with det(J) ≤ 0  (↓ better)"],
        ["Mutual Information",            "Intensity-based alignment quality, no labels required  (↑ better)"],
        ["Wall-clock Runtime",            "Seconds per registration pair — classical vs. DL inference"],
    ]
    col_w = [Inches(3.80), Inches(8.33)]
    add_table(sl, data, col_w, ML, CT + Inches(1.32), CW, row_h=Inches(0.46))

    # Output note
    add_tb(sl,
           "Outputs per method:  warped image  ·  displacement field  ·  "
           "per-metric scores  ·  wall-clock runtime",
           ML, CT + Inches(4.25), CW, Inches(0.45),
           size=13, italic=True, color=GRAY)

    add_footer(sl)
    add_notes(sl,
        "All eight methods implement the same RegistrationMethod interface, which means "
        "they all go through the same evaluation pipeline. That's the core of making this "
        "a fair comparison — no method gets special treatment.\n\n"
        "I'm evaluating along five axes. Dice Similarity Coefficient measures how well "
        "anatomical labels overlap after registration — higher is better. Target "
        "Registration Error measures landmark distance in millimetres — lower is better. "
        "The Jacobian determinant tells us about deformation quality: specifically, the "
        "percentage of voxels where the determinant is negative, which indicates physically "
        "impossible folding. For diffeomorphic methods, this should be zero. Mutual "
        "Information is an intensity-based metric that doesn't require segmentation labels. "
        "And finally, runtime — I want to quantify how much faster deep learning inference "
        "is compared to classical per-pair optimization."
    )


def slide_timeline(prs):
    sl = blank_slide(prs)
    add_header(sl, "Timeline & Current Status")

    data = [
        ["Month", "Milestone",                                               "Status"],
        ["1–2",   "Literature review, environment setup, preprocessing",      "✅  Done"],
        ["1–2",   "Classical baselines (FFD, SVF) implemented",               "✅  Done"],
        ["3–4",   "All DL architectures implemented & smoke-tested",          "✅  Done"],
        ["3–4",   "Training on IXI-T2 brain dataset (running)",               "🔄  In progress"],
        ["4",     "VerSe2020 vertebra dataset + full evaluation",             "⬜  Next"],
        ["5",     "Comparative analysis, ablations, SVF hypothesis test",     "⬜  Planned"],
        ["6",     "Final report & presentation",                              "⬜  Planned"],
    ]
    row_bgs = [DONE_BG, DONE_BG, DONE_BG, PROG_BG, None, None, None]
    col_w   = [Inches(1.20), Inches(8.23), Inches(2.70)]
    add_table(sl, data, col_w, ML, CT, CW, row_h=Inches(0.43), row_bgs=row_bgs)

    # Expected outcome callout
    add_callout(sl, [
        ("Expected outcome:",              13, True,  GRAY, 0),
        ("A reproducible benchmarking suite that the community can use to evaluate "
         "new registration methods against consistent, well-documented baselines.",
         14, False, DARK, 4),
    ], ML, CT + Inches(3.75), CW, Inches(1.00))

    add_footer(sl)
    add_notes(sl,
        "In terms of where I am: the first two months covered the literature review, "
        "environment setup, and preprocessing pipeline. The classical baselines — FFD and "
        "SVF — are both implemented, tested on a synthetic phantom, and ready to evaluate. "
        "All six deep learning architectures are implemented and smoke-tested.\n\n"
        "Right now, VoxelMorph and DeepAli U-Net are actively training on IXI-T2 — "
        "they're about 85 epochs into a 500-epoch run. Convergence looks healthy.\n\n"
        "The next step is finishing training on all six DL methods and running the full "
        "evaluation pipeline across all eight methods and both datasets — that's month 4. "
        "Month 5 is comparative analysis including the SVF hypothesis test. Month 6 is the "
        "final report.\n\n"
        "The expected outcome is a benchmarking suite that can serve as a community "
        "reference — reproducible and easy to extend with new methods."
    )


def slide_questions(prs):
    sl = blank_slide(prs)
    add_rect(sl, 0, 0, SW, SH, BLUE)
    add_rect(sl, SW * 0.72, 0, SW * 0.28, SH, BLUE_DARK)
    add_rect(sl, ML, Inches(3.65), CW * 0.60, Inches(0.04), WHITE)

    add_tb(sl, "Questions?",
           0, Inches(2.65), SW, Inches(1.10),
           size=54, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    add_tb(sl, "Thank you",
           0, Inches(3.90), SW, Inches(0.65),
           size=22, italic=True, color=BLUE_PALE, align=PP_ALIGN.CENTER)

    add_notes(sl,
        "That's the overview. Happy to take any questions on the methods, the experimental "
        "setup, or anything else."
    )


# ─────────────────────────── main ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Generate the kickoff presentation .pptx"
    )
    parser.add_argument(
        "--output", "-o",
        default="docs/kickoff_presentation.pptx",
        help="Output file path (default: docs/kickoff_presentation.pptx)",
    )
    args = parser.parse_args()

    prs = Presentation()
    prs.slide_width  = SW
    prs.slide_height = SH

    slide_title(prs)
    slide_why(prs)
    slide_goal(prs)
    slide_methods(prs)
    slide_eval(prs)
    slide_timeline(prs)
    slide_questions(prs)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out))
    print(f"Saved: {out}  ({prs.slides.__len__()} slides)")


if __name__ == "__main__":
    main()
