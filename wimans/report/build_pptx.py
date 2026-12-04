"""Build a clean, visual 9-slide PowerPoint presentation for WiMANS."""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_DATA_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

OUT_PATH = Path(__file__).resolve().parent / "wimans_presentation.pptx"

# Palette: Teal Trust + Midnight
NAVY = RGBColor(0x0F, 0x17, 0x2A)
NAVY_CARD = RGBColor(0x1E, 0x29, 0x3B)
SLATE_LIGHT = RGBColor(0xF8, 0xFA, 0xFC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
CARD_TINT = RGBColor(0xE2, 0xE8, 0xF0)
TEAL_TINT = RGBColor(0xE0, 0xF2, 0xFE)
TEXT_DARK = RGBColor(0x0F, 0x17, 0x2A)
TEXT_MUTED = RGBColor(0x47, 0x55, 0x69)
TEXT_LIGHT_MUTED = RGBColor(0x94, 0xA3, 0xB8)
TEAL = RGBColor(0x02, 0x80, 0x90)
MINT = RGBColor(0x00, 0xA8, 0x96)
CORAL = RGBColor(0xE1, 0x1D, 0x48)

FONT = "Arial"


def _set_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_rect(slide, x: float, y: float, w: float, h: float, fill_color: RGBColor, *, rounded: bool = True, border_color: RGBColor | None = None):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        shp.adjustments[0] = 0.06
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    if border_color is not None:
        shp.line.color.rgb = border_color
        shp.line.width = Pt(1)
    else:
        shp.line.fill.background()
    return shp


def _add_text(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    *,
    size: int = 15,
    bold: bool = False,
    color: RGBColor = TEXT_DARK,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return tb


def _add_bullets(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    items: list[tuple[str, str]],
    *,
    size: int = 15,
    color: RGBColor = TEXT_DARK,
    space_after: int = 10,
):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        if lead:
            r1 = p.add_run()
            r1.text = lead + " "
            r1.font.name = FONT
            r1.font.size = Pt(size)
            r1.font.bold = True
            r1.font.color.rgb = color
        r2 = p.add_run()
        r2.text = body
        r2.font.name = FONT
        r2.font.size = Pt(size)
        r2.font.bold = False
        r2.font.color.rgb = color
    return tb


def _add_header(slide, title: str, subtitle: str, slide_num: int, *, dark: bool = False) -> None:
    title_c = WHITE if dark else TEXT_DARK
    sub_c = TEXT_LIGHT_MUTED if dark else TEXT_MUTED
    _add_text(slide, 0.7, 0.45, 11.2, 0.6, title, size=32, bold=True, color=title_c)
    _add_text(slide, 0.7, 1.05, 11.2, 0.4, subtitle, size=15, color=sub_c)
    _add_text(slide, 12.1, 7.0, 0.6, 0.3, f"{slide_num} / 9", size=11, color=sub_c, align=PP_ALIGN.RIGHT)


def build_deck() -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # --- SLIDE 1: Title (Dark) ---
    s1 = prs.slides.add_slide(blank)
    _set_bg(s1, NAVY)
    _add_text(s1, 0.9, 1.6, 11.5, 1.2, "WiMANS: Wi-Fi Sensing with LLMs", size=44, bold=True, color=WHITE)
    _add_text(s1, 0.9, 2.75, 11.0, 0.7, "Detecting People and Activities Using Standard Wi-Fi Signals", size=22, color=MINT)
    _add_text(s1, 0.9, 3.55, 10.0, 0.5, "December 4, 2026  |  Group-Disjoint Evaluation (No Data Leakage)", size=15, color=TEXT_LIGHT_MUTED)

    pills = [
        ("11,286", "Wi-Fi CSI Recordings"),
        ("Widar2.0 + 3.0", "RF Signal Physics"),
        ("98.3% / 97.0%", "Unseen Presence Accuracy"),
    ]
    for i, (big, lbl) in enumerate(pills):
        px = 0.9 + i * 3.9
        _add_rect(s1, px, 4.7, 3.6, 1.45, NAVY_CARD)
        _add_text(s1, px + 0.25, 4.9, 3.1, 0.6, big, size=28, bold=True, color=MINT)
        _add_text(s1, px + 0.25, 5.55, 3.1, 0.4, lbl, size=14, color=TEXT_LIGHT_MUTED)

    # --- SLIDE 2: Goal (3 Cards) ---
    s2 = prs.slides.add_slide(blank)
    _set_bg(s2, SLATE_LIGHT)
    _add_header(s2, "Project Goal", "Sensing people and actions using Wi-Fi signals — no cameras, no wearables", 2)

    cards2 = [
        ("01", "Presence Detection", "Detect if at least one person is in the room or if the room is empty."),
        ("02", "User Counting", "Estimate how many people are present (0, 1, or 2+ users) from signal motion."),
        ("03", "Activity Recognition", "Classify 9 human activities by combining RF physics with LLM reasoning."),
    ]
    for i, (num, head, desc) in enumerate(cards2):
        cx = 0.7 + i * 4.05
        _add_rect(s2, cx, 1.9, 3.8, 3.6, WHITE, border_color=CARD_TINT)
        badge = _add_rect(s2, cx + 0.3, 2.2, 0.75, 0.55, TEAL)
        _add_text(s2, cx + 0.3, 2.23, 0.75, 0.5, num, size=18, bold=True, color=WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        _add_text(s2, cx + 0.3, 3.0, 3.2, 0.5, head, size=20, bold=True, color=TEXT_DARK)
        _add_text(s2, cx + 0.3, 3.6, 3.2, 1.5, desc, size=15, color=TEXT_MUTED)

    _add_rect(s2, 0.7, 5.8, 11.9, 0.9, TEAL_TINT)
    _add_text(s2, 0.95, 5.95, 11.4, 0.6, "Key Principle: All thresholds and prompt rules are learned strictly from training groups — never from unseen test data.", size=15, bold=True, color=TEAL, valign=MSO_ANCHOR.MIDDLE)

    # --- SLIDE 3: Dataset ---
    s3 = prs.slides.add_slide(blank)
    _set_bg(s3, SLATE_LIGHT)
    _add_header(s3, "WiMANS Dataset & Split", "3 x 3 MIMO Wi-Fi CSI recorded at 1000 Hz across 3 rooms and 2 bands", 3)

    _add_rect(s3, 0.7, 1.85, 5.6, 4.7, WHITE, border_color=CARD_TINT)
    _add_text(s3, 1.0, 2.15, 5.0, 0.9, "11,286", size=54, bold=True, color=TEAL)
    _add_text(s3, 1.0, 3.1, 5.0, 0.45, "Total Wi-Fi CSI Recordings", size=18, bold=True, color=TEXT_DARK)
    _add_bullets(s3, 1.0, 3.75, 5.0, 2.5, [
        ("Present (1–5 users):", "10,692 samples (94.7%)"),
        ("Absent (0 users):", "594 empty-room samples (5.3%)"),
        ("Bands & Rooms:", "2.4 & 5 GHz in 3 indoor rooms"),
        ("Activities (9):", "nothing, walk, rotation, jump, wave, lie_down, pick_up, sit_down, stand_up"),
    ], size=14, color=TEXT_MUTED, space_after=8)

    _add_rect(s3, 6.7, 1.85, 5.9, 2.2, WHITE, border_color=CARD_TINT)
    _add_text(s3, 7.0, 2.05, 5.3, 0.45, "Group-Disjoint 80 / 20 Split", size=20, bold=True, color=TEXT_DARK)
    _add_text(s3, 7.0, 2.6, 2.5, 0.65, "9,009", size=34, bold=True, color=TEAL)
    _add_text(s3, 7.0, 3.25, 2.5, 0.4, "Train (495 empty)", size=14, color=TEXT_MUTED)
    _add_text(s3, 9.7, 2.6, 2.5, 0.65, "2,277", size=34, bold=True, color=MINT)
    _add_text(s3, 9.7, 3.25, 2.5, 0.4, "Unseen Test (99 empty)", size=14, color=TEXT_MUTED)

    _add_rect(s3, 6.7, 4.35, 5.9, 2.2, TEAL_TINT)
    _add_text(s3, 7.0, 4.55, 5.3, 0.45, "Why Group-Disjoint Matters", size=18, bold=True, color=TEAL)
    _add_text(s3, 7.0, 5.05, 5.3, 1.2, "Test groups contain completely unseen people and sessions, preventing the model from memorizing room or user quirks.", size=15, color=TEXT_DARK)

    # --- SLIDE 4: Signal Cleaning Pipeline (4-step flow) ---
    s4 = prs.slides.add_slide(blank)
    _set_bg(s4, SLATE_LIGHT)
    _add_header(s4, "How We Clean the Wi-Fi Signal", "Four physics steps turn noisy raw CSI into clean human motion features", 4)

    steps4 = [
        ("1. Phase Velocity", "Compares RX antenna pairs to cancel hardware phase noise."),
        ("2. Noise Removal", "Removes static wall and furniture reflections (Widar2.0)."),
        ("3. Speed Spectrum", "Uses PCA + STFT to track movement speed over time (Widar3.0)."),
        ("4. Range Smoothing", "Kalman filter combines delay and speed into a smooth track."),
    ]
    for i, (st_title, st_desc) in enumerate(steps4):
        sx = 0.7 + i * 3.08
        _add_rect(s4, sx, 2.0, 2.75, 3.2, WHITE, border_color=CARD_TINT)
        _add_rect(s4, sx + 0.2, 2.2, 2.35, 0.5, TEAL)
        _add_text(s4, sx + 0.2, 2.22, 2.35, 0.46, st_title, size=15, bold=True, color=WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        _add_text(s4, sx + 0.22, 2.95, 2.3, 1.9, st_desc, size=15, color=TEXT_MUTED)
        if i < 3:
            _add_text(s4, sx + 2.75, 3.3, 0.33, 0.5, ">", size=22, bold=True, color=TEAL, align=PP_ALIGN.CENTER)

    _add_rect(s4, 0.7, 5.55, 11.9, 1.0, WHITE, border_color=CARD_TINT)
    _add_text(s4, 0.95, 5.7, 11.4, 0.7, "Implemented in src/preprocessing/csi_physics.py and verified with 11 unit tests on synthetic and real CSI.", size=15, color=TEXT_DARK, valign=MSO_ANCHOR.MIDDLE)

    # --- SLIDE 5: Results Chart ---
    s5 = prs.slides.add_slide(blank)
    _set_bg(s5, SLATE_LIGHT)
    _add_header(s5, "Results on Unseen Test Data", "Accuracy across presence, user count, coarse activity, and 9-class activity", 5)

    chart_data = CategoryChartData()
    chart_data.categories = [
        "V12 Widar2.0 (9-Class)",
        "V11 Widar3.0 (9-Class)",
        "Coarse V1 (3-Class)",
        "User Count V1 (0/1/2+)",
        "V0 Presence (198)",
        "V0 Presence (60)",
    ]
    chart_data.add_series("Accuracy (%)", (15.6, 17.8, 51.1, 80.0, 97.0, 98.3))

    chart_frame = s5.shapes.add_chart(
        XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.7), Inches(1.75), Inches(7.7), Inches(5.0), chart_data
    )
    chart = chart_frame.chart
    chart.has_legend = False
    chart.has_title = False
    plot = chart.plots[0]
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.position = XL_DATA_LABEL_POSITION.OUTSIDE_END
    dl.font.name = FONT
    dl.font.size = Pt(12)
    dl.font.bold = True
    dl.font.color.rgb = TEXT_DARK
    dl.number_format = '0.0"%"'
    for s in plot.series:
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = TEAL
    chart.value_axis.maximum_scale = 115.0
    chart.value_axis.minimum_scale = 0.0
    chart.value_axis.tick_labels.font.name = FONT
    chart.value_axis.tick_labels.font.size = Pt(11)
    chart.category_axis.tick_labels.font.name = FONT
    chart.category_axis.tick_labels.font.size = Pt(12)

    _add_rect(s5, 8.7, 1.85, 3.9, 1.5, TEAL_TINT)
    _add_text(s5, 8.95, 2.0, 3.4, 0.55, "98.33% / 96.97%", size=26, bold=True, color=TEAL)
    _add_text(s5, 8.95, 2.6, 3.4, 0.6, "Binary presence works reliably across unseen rooms.", size=14, color=TEXT_DARK)

    _add_rect(s5, 8.7, 3.55, 3.9, 1.5, WHITE, border_color=CARD_TINT)
    _add_text(s5, 8.95, 3.7, 3.4, 0.55, "80.00%", size=26, bold=True, color=MINT)
    _add_text(s5, 8.95, 4.3, 3.4, 0.6, "3-class user counting (0 / 1 / 2+) on 90 unseen samples.", size=14, color=TEXT_DARK)

    _add_rect(s5, 8.7, 5.25, 3.9, 1.5, WHITE, border_color=CARD_TINT)
    _add_text(s5, 8.95, 5.4, 3.4, 0.55, "13% – 18%", size=26, bold=True, color=CORAL)
    _add_text(s5, 8.95, 6.0, 3.4, 0.6, "9-class unseen activity remains near random (11.1%).", size=14, color=TEXT_DARK)

    # --- SLIDE 6: Why Presence Works ---
    s6 = prs.slides.add_slide(blank)
    _set_bg(s6, SLATE_LIGHT)
    _add_header(s6, "Why Presence Detection Works (97%–98%)", "Phase velocity clearly separates empty rooms from occupied rooms", 6)

    _add_rect(s6, 0.7, 1.85, 5.8, 4.75, WHITE, border_color=CARD_TINT)
    _add_text(s6, 1.0, 2.1, 5.2, 0.45, "Signal Separation (phase_vel_rms)", size=20, bold=True, color=TEXT_DARK)
    _add_rect(s6, 1.0, 2.75, 5.2, 1.15, CARD_TINT)
    _add_text(s6, 1.2, 2.88, 4.8, 0.4, "Empty Room (0 users): ~0.25", size=18, bold=True, color=TEXT_DARK)
    _add_text(s6, 1.2, 3.3, 4.8, 0.4, "Flat signal phase — static room reflections only.", size=14, color=TEXT_MUTED)
    _add_rect(s6, 1.0, 4.15, 5.2, 1.15, TEAL_TINT)
    _add_text(s6, 1.2, 4.28, 4.8, 0.4, "Person Present (1–5 users): ~0.61", size=18, bold=True, color=TEAL)
    _add_text(s6, 1.2, 4.7, 4.8, 0.4, "Body motion and breathing modulate phase (F = 379).", size=14, color=TEXT_DARK)
    _add_text(s6, 1.0, 5.6, 5.2, 0.6, "Train midpoint threshold: 0.3856", size=15, bold=True, color=TEAL)

    _add_rect(s6, 6.8, 1.85, 5.8, 4.75, WHITE, border_color=CARD_TINT)
    _add_text(s6, 7.1, 2.1, 5.2, 0.45, "Prompt Cleanup Impact", size=20, bold=True, color=TEXT_DARK)
    _add_bullets(s6, 7.1, 2.8, 5.2, 3.4, [
        ("Before (51.67%):", "Noisy room-dependent SNR metrics caused 29 false alarms in meeting_room."),
        ("After (98.33% on 60):", "Clean prompt anchored on phase_vel_rms achieved 59/60 (FP=0, FN=1)."),
        ("All 198 Unseen (96.97%):", "Detected 95/99 present samples with only 2 false alarms (F1 = 0.9694)."),
        ("Beats raw threshold:", "Recovered 9 boundary cases over the 93.43% threshold baseline."),
    ], size=15, color=TEXT_MUTED, space_after=12)

    # --- SLIDE 7: Why 9-Class Activity is Hard ---
    s7 = prs.slides.add_slide(blank)
    _set_bg(s7, SLATE_LIGHT)
    _add_header(s7, "Why 9-Class Activity Is Hard (13%–18%)", "Both LLMs and classical nearest-centroid plateau on unseen Groups 77 & 92", 7)

    cards7 = [
        ("Too Few Examples", "Only 5 training samples per activity (45 total) across mixed rooms and bands."),
        ("Lost Motion Shape", "Turning 3-second spectrograms into single summary numbers drops time structure."),
        ("Unseen Domains", "2.4 vs 5 GHz bands and new room layouts shift raw amplitude and Doppler."),
    ]
    for i, (h, b) in enumerate(cards7):
        cx = 0.7 + i * 4.05
        _add_rect(s7, cx, 1.95, 3.8, 3.2, WHITE, border_color=CARD_TINT)
        _add_text(s7, cx + 0.3, 2.25, 3.2, 0.5, h, size=20, bold=True, color=CORAL)
        _add_text(s7, cx + 0.3, 2.95, 3.2, 1.8, b, size=15, color=TEXT_MUTED)

    _add_rect(s7, 0.7, 5.45, 11.9, 1.1, TEAL_TINT)
    _add_text(s7, 0.95, 5.6, 11.4, 0.8, "Key Finding: Physics features alone are not enough when compressed into 45-sample scalar summaries — sequence models (like CNN-GRU) trained on full splits are needed for 9-class recognition.", size=15, color=TEXT_DARK, valign=MSO_ANCHOR.MIDDLE)

    # --- SLIDE 8: Limitations ---
    s8 = prs.slides.add_slide(blank)
    _set_bg(s8, SLATE_LIGHT)
    _add_header(s8, "Limitations", "Current constraints of the dataset, hardware setup, and scalar LLM approach", 8)

    lims = [
        ("Single Wi-Fi Link", "WiMANS uses one 3x3 MIMO link, so multi-receiver 2D velocity tracking (Widar3.0) cannot be applied directly."),
        ("Empty-Room Test Band", "All 99 unseen empty-room samples are 2.4 GHz only; 5 GHz empty-room generalization is untested here."),
        ("Summary-Only Inputs", "LLMs read text summary quartiles rather than full 2D time-frequency spectrograms."),
        ("Hardware Gain Jumps", "Receiver auto-gain (AGC) and distance changes still add noise across rooms."),
    ]
    for i, (lh, lb) in enumerate(lims):
        col = i % 2
        row = i // 2
        lx = 0.7 + col * 6.1
        ly = 1.85 + row * 2.45
        _add_rect(s8, lx, ly, 5.8, 2.15, WHITE, border_color=CARD_TINT)
        _add_text(s8, lx + 0.3, ly + 0.25, 5.2, 0.45, lh, size=18, bold=True, color=TEAL)
        _add_text(s8, lx + 0.3, ly + 0.8, 5.2, 1.15, lb, size=15, color=TEXT_MUTED)

    # --- SLIDE 9: Conclusion & References (Dark) ---
    s9 = prs.slides.add_slide(blank)
    _set_bg(s9, NAVY)
    _add_header(s9, "Conclusion & References", "Summary of findings and key research papers", 9, dark=True)

    _add_rect(s9, 0.7, 1.85, 5.7, 4.75, NAVY_CARD)
    _add_text(s9, 1.0, 2.1, 5.1, 0.45, "Conclusions", size=22, bold=True, color=MINT)
    _add_bullets(s9, 1.0, 2.75, 5.1, 3.5, [
        ("Presence Works (97%–98%):", "Phase velocity reliably separates empty and occupied rooms on unseen data."),
        ("User Counting Works (80%):", "Coarse 0 / 1 / 2+ counting generalizes well across unseen groups."),
        ("9-Class Needs Sequences:", "Fine activity recognition (13%–18%) requires sequence models on full splits."),
    ], size=15, color=WHITE, space_after=14)

    _add_rect(s9, 6.7, 1.85, 5.9, 4.75, NAVY_CARD)
    _add_text(s9, 7.0, 2.1, 5.3, 0.45, "References", size=22, bold=True, color=MINT)
    _add_bullets(s9, 7.0, 2.75, 5.3, 3.6, [
        ("Widar2.0:", "Qian et al., ACM MobiSys, 2018."),
        ("Widar3.0:", "Zhang et al., IEEE TPAMI, vol. 44, no. 11, 2022."),
        ("WiMANS:", "arXiv:2402.09430, 2024."),
        ("Wi-Chat:", "H. Zhang, Y. Ren, H. Yuan, J. Zhang, Y. Shen (ALOHA Lab, UH Manoa & USF)."),
        ("CARM:", "Wang et al., ACM MobiCom, 2015."),
    ], size=14, color=TEXT_LIGHT_MUTED, space_after=12)

    prs.save(str(OUT_PATH))
    print(f"Saved {OUT_PATH} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    build_deck()
