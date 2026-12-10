"""
Build the UPES Synopsis Presentation v3 with:
 - System Design Architecture slide
 - Proper re-ordered slides (References & Thank You strictly at the end)
 - TOC as a clean native table
 - Clean Problem Statement, Datasets, 16-Joint Table, Augmentation, Input/Heatmap, Loss, Architecture, Comparison, Results, Demo, Evolution
"""

import os
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE

TEMPLATE_PATH = r"C:\Users\Shahid Khan\.gemini\antigravity\brain\486c922e-a32b-4bb1-89fa-855cabdbaf06\.user_uploaded\media_1796056491578_32f3ada6.pptx"
OUTPUT_PATH = r"C:\FitnessVision\AI_Exercise_Posture_Analysis_System_Synopsis_v3.pptx"

# Visualization images for final model results
VIZ_DIR = r"C:\FitnessVision\visualizations\pose_vision_16j"
VIZ_IMAGES = ["sample_000.png", "sample_010.png", "sample_018.png", "sample_025.png"]

# Color palette
C_UPES_RED = RGBColor(192, 0, 0)
C_DARK = RGBColor(15, 23, 42)
C_TEXT = RGBColor(30, 41, 59)
C_MUTED = RGBColor(71, 85, 105)
C_BLUE = RGBColor(14, 116, 144)
C_GREEN = RGBColor(16, 149, 106)
C_ORANGE = RGBColor(194, 65, 12)
C_CARD = RGBColor(248, 250, 252)
C_BORDER = RGBColor(203, 213, 225)
C_WHITE = RGBColor(255, 255, 255)

FOOTER = "AI Exercise Posture Analysis System, BCA Sem 5 Project"


def footer(slide):
    tb = slide.shapes.add_textbox(Inches(3.8), Inches(6.85), Inches(5.8), Inches(0.4))
    p = tb.text_frame.paragraphs[0]
    p.text = FOOTER
    p.font.size = Pt(11)
    p.font.name = "Calibri"
    p.font.color.rgb = RGBColor(128, 128, 128)
    p.alignment = PP_ALIGN.CENTER


def card(slide, left, top, w, h, fill=C_CARD, border=C_BORDER):
    s = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, w, h)
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if border:
        s.line.color.rgb = border
        s.line.width = Pt(1.5)
    else:
        s.line.fill.background()
    return s


def textbox(slide, left, top, w, h):
    tb = slide.shapes.add_textbox(left, top, w, h)
    tb.text_frame.word_wrap = True
    return tb.text_frame


def set_p(tf, text, size=14, bold=False, color=C_TEXT, name="Calibri", align=None, space_before=0, italic=False, first=False):
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.text = text
    p.font.size = Pt(size)
    p.font.bold = bold
    p.font.name = name
    p.font.color.rgb = color
    p.font.italic = italic
    if align:
        p.alignment = align
    if space_before:
        p.space_before = Pt(space_before)
    return p


def bold_body(tf, head, body, hsize=13, bsize=12.5, hcol=C_TEXT, bcol=C_MUTED, sp=6):
    p = tf.add_paragraph()
    p.space_before = Pt(sp)
    r1 = p.add_run()
    r1.text = head + " "
    r1.font.size = Pt(hsize)
    r1.font.bold = True
    r1.font.name = "Calibri"
    r1.font.color.rgb = hcol
    r2 = p.add_run()
    r2.text = body
    r2.font.size = Pt(bsize)
    r2.font.bold = False
    r2.font.name = "Calibri"
    r2.font.color.rgb = bcol
    return p


def style_table_cell(cell, text, size=11, bold=False, color=C_TEXT, fill=None, align=PP_ALIGN.LEFT):
    cell.text = text
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    if fill:
        cell.fill.solid()
        cell.fill.fore_color.rgb = fill
    p = cell.text_frame.paragraphs[0]
    p.font.size = Pt(size)
    p.font.bold = bold
    p.font.name = "Calibri"
    p.font.color.rgb = color
    p.alignment = align
    cell.margin_top = Emu(36000)
    cell.margin_bottom = Emu(36000)
    cell.margin_left = Emu(72000)
    cell.margin_right = Emu(72000)


def build():
    prs = Presentation(TEMPLATE_PATH)

    # Fix existing footer placeholders
    for sl in prs.slides:
        for sh in sl.shapes:
            if sh.has_text_frame and "<<Project Title>>" in sh.text_frame.text:
                sh.text_frame.text = FOOTER

    ref_slide = prs.slides[6]
    thank_slide = prs.slides[7]

    content_layout = prs.slide_masters[4].slide_layouts[0]

    def new_slide(title):
        s = prs.slides.add_slide(content_layout)
        s.shapes[0].text_frame.text = title
        p = s.shapes[0].text_frame.paragraphs[0]
        p.font.name = "Calibri"
        p.font.size = Pt(28)
        p.font.bold = True
        p.font.color.rgb = C_DARK
        s.shapes[1].text_frame.text = ""
        footer(s)
        return s

    # ===========================================================
    # SLIDE 3: TABLE OF CONTENTS
    # ===========================================================
    s3 = prs.slides[2]
    for sh in list(s3.shapes):
        if sh.name == "Rectangle 1":
            sh.text_frame.text = ""
            tf = sh.text_frame
            tf.word_wrap = True

            toc_items = [
                ("1", "Introduction & Background"),
                ("2", "Problem Statement & Objectives"),
                ("3", "System Design & End-to-End Pipeline"),
                ("4", "Datasets: MPII, COCO & Unified Dataset"),
                ("5", "16-Joint Annotation Schema"),
                ("6", "Preprocessing & Data Augmentation"),
                ("7", "Model Input & Heatmap Targets"),
                ("8", "Loss Function & Training Setup"),
                ("9", "PoseVision-16: Final Architecture"),
                ("10", "Model Comparison & Benchmarks"),
                ("11", "Prediction Results & Visualizations"),
                ("12", "Final Model Output & Video Demo"),
                ("13", "Training Pipeline Evolution"),
                ("14", "References"),
            ]

            tbl_shape = s3.shapes.add_table(
                len(toc_items), 2,
                Inches(1.8), Inches(1.55), Inches(9.7), Inches(5.1)
            )
            tbl = tbl_shape.table
            tbl.columns[0].width = Inches(0.8)
            tbl.columns[1].width = Inches(8.9)

            for i, (num, topic) in enumerate(toc_items):
                c0 = tbl.cell(i, 0)
                style_table_cell(c0, num, size=12, bold=True, color=C_BLUE,
                                 fill=C_WHITE if i % 2 == 0 else RGBColor(241, 245, 249),
                                 align=PP_ALIGN.CENTER)
                c1 = tbl.cell(i, 1)
                style_table_cell(c1, topic, size=12, bold=False, color=C_TEXT,
                                 fill=C_WHITE if i % 2 == 0 else RGBColor(241, 245, 249))

    # ===========================================================
    # SLIDE 6: PROBLEM STATEMENT & OBJECTIVES
    # ===========================================================
    s6 = prs.slides[5]
    s6.shapes[1].text_frame.text = ""

    ps_cards = [
        ("The Gap We Found",
         "Most pose estimation apps either use complex 33-point models requiring "
         "heavy hardware, or skip key body points like the pelvis and spine — "
         "which are vital to check exercise posture. There is no lightweight solution "
         "balancing accuracy, real-time speed, and biomechanical posture analysis.",
         C_BLUE),
        ("What We're Solving",
         "Home fitness enthusiasts lack instant, accessible feedback on exercise form "
         "(squat depth, spine alignment, elbow flare). We build an AI system running on "
         "a standard single webcam that tracks 16 joints in real-time, counts reps, "
         "and alerts users whenever posture deviates from safe kinematics.",
         C_UPES_RED),
        ("Key Questions We Addressed",
         "1. Can we combine heterogeneous datasets (MPII + COCO) into one unified "
         "corpus without label corruption?\n"
         "2. How do we supervise joints absent in COCO (pelvis, neck, thorax)? "
         "→ Solved via custom joint-masked loss function.",
         C_ORANGE),
        ("Project Objectives",
         "• Build a unified 115,000-image dataset with zero train/test leakage.\n"
         "• Train a high-accuracy 16-joint pose model achieving >88% PCK@0.2.\n"
         "• Run inference at 30+ FPS on consumer laptops.\n"
         "• Implement automatic rep counting & biomechanical posture feedback.",
         C_GREEN),
    ]
    for i, (head, body_text, hcol) in enumerate(ps_cards):
        row = i // 2
        col = i % 2
        left = Inches(0.85 + col * 5.85)
        top = Inches(1.55 + row * 2.5)
        card(s6, left, top, Inches(5.65), Inches(2.35))
        tf = textbox(s6, left + Inches(0.2), top + Inches(0.12), Inches(5.25), Inches(2.1))
        set_p(tf, head, size=17, bold=True, color=hcol, first=True)
        set_p(tf, body_text, size=12.5, color=C_TEXT, space_before=5)

    # ===========================================================
    # SLIDE: SYSTEM DESIGN & END-TO-END PIPELINE (NEW!)
    # ===========================================================
    s_sys = new_slide("3. System Design & End-to-End Architecture")

    # Top pipeline flow cards (4 sequential stages across top)
    stages = [
        ("Stage 1: Input & Ingestion",
         "• Video stream / Webcam feed\n• Frame extraction (30 FPS)\n• Color space normalization\n• Person detection & cropping",
         C_BLUE),
        ("Stage 2: Preprocessing",
         "• Aspect-ratio letterbox\n• 256×256 standard scale\n• Pixel norm to [-1, 1]\n• Coordinate tracker setup",
         C_ORANGE),
        ("Stage 3: Pose Inference",
         "• ResNet-50 Deep Encoder\n• 3× Deconvolution Head\n• 16 Heatmaps (64×64)\n• Argmax joint peak locator",
         C_GREEN),
        ("Stage 4: Posture & Analytics",
         "• Kinetic angle calculator\n• Biomechanical rule checks\n• Repetition state machine\n• Visual HUD & audio alerts",
         C_UPES_RED),
    ]

    for idx, (st_title, st_body, st_color) in enumerate(stages):
        bx = Inches(0.85 + idx * 2.95)
        card(s_sys, bx, Inches(1.55), Inches(2.8), Inches(2.4), border=st_color)
        tf = textbox(s_sys, bx + Inches(0.15), Inches(1.65), Inches(2.5), Inches(2.2))
        set_p(tf, st_title, size=14, bold=True, color=st_color, first=True)
        set_p(tf, st_body, size=11.5, color=C_TEXT, space_before=6)

    # Bottom detailed architectural breakdown (2 wide cards)
    card(s_sys, Inches(0.85), Inches(4.15), Inches(5.75), Inches(2.45))
    tf_left = textbox(s_sys, Inches(1.05), Inches(4.25), Inches(5.35), Inches(2.25))
    set_p(tf_left, "Core Software Subsystems", size=16, bold=True, color=C_BLUE, first=True)
    for h, b in [
        ("Vision Engine (TensorFlow/Keras):", "Executes PoseVision-16 model, loads weights via FP16 Tensor Cores, delivers 16 coordinate pairs per frame."),
        ("Geometry & Angle Engine:", "Calculates biomechanical joint angles: Knee flexion (Hip-Knee-Ankle), Back angle (Shoulder-Hip-Knee), and Elbow angle."),
        ("Exercise State Machine:", "Tracks movement phase (Eccentric descent → Bottom pause → Concentric ascent) to accurately register repetitions."),
    ]:
        bold_body(tf_left, f"• {h}", b, hsize=12, bsize=11.5, sp=4)

    card(s_sys, Inches(6.85), Inches(4.15), Inches(5.65), Inches(2.45))
    tf_right = textbox(s_sys, Inches(7.05), Inches(4.25), Inches(5.25), Inches(2.25))
    set_p(tf_right, "Real-Time User Feedback & Deployment", size=16, bold=True, color=C_GREEN, first=True)
    for h, b in [
        ("Visual Skeletal HUD:", "Overlays colored bone links on live video: Green = safe kinematic alignment, Red = joint form deviation."),
        ("Audio / Visual Warning Alerts:", "Displays instant cues: 'Keep Back Straight', 'Go Deeper in Squat', 'Knees Caving In'."),
        ("Hardware Efficiency:", "Runs seamlessly on mid-tier consumer hardware (NVIDIA RTX laptop GPU / CPU OpenVINO fallback at 30+ FPS)."),
    ]:
        bold_body(tf_right, f"• {h}", b, hsize=12, bsize=11.5, sp=4)

    # ===========================================================
    # SLIDE: Datasets Used
    # ===========================================================
    s_ds = new_slide("4. Datasets: MPII, COCO & Unified Dataset")
    dsets = [
        ("MPII Human Pose",
         "Original benchmark: 24,984 images, 16-joint annotations.",
         [("Pros:", True, C_GREEN),
          ("• Native 16-joint skeleton with pelvis, thorax, and head top.", False, C_TEXT),
          ("• Contains workout and gym activity postures.", False, C_TEXT),
          ("Limitations:", True, C_UPES_RED),
          ("• Only 19,919 usable crops — not enough for deep learning.", False, C_TEXT),
          ("• Heavy background clutter causes overfitting.", False, C_TEXT)]),
        ("COCO Keypoints 2017",
         "Large-scale: 100,000+ diverse person instances.",
         [("Pros:", True, C_GREEN),
          ("• Massive scale: 62k+ high-quality person crops.", False, C_TEXT),
          ("• Diverse lighting, body shapes, camera angles.", False, C_TEXT),
          ("Limitations:", True, C_UPES_RED),
          ("• Uses 17 joints (includes face points, lacks pelvis/thorax).", False, C_TEXT),
          ("• Can't directly train a 16-joint model on COCO alone.", False, C_TEXT)]),
        ("Our Solution: Unified Dataset",
         "Combined best of both worlds → 115,000 samples.",
         [("What We Did:", True, C_BLUE),
          ("• Merged MPII (19.9k) + COCO (95k) into one dataset.", False, C_TEXT),
          ("• Mapped all joints to a standard 16-joint format.", False, C_TEXT),
          ("• Used 'joint masking' so COCO's missing joints (pelvis, thorax) don't hurt training.", False, C_TEXT),
          ("Result:", True, C_ORANGE),
          ("• 115,000 total samples with 80/10/10 train/val/test split.", False, C_TEXT),
          ("• Zero data leakage between splits.", False, C_TEXT)]),
    ]
    for i, (title, sub, bullets) in enumerate(dsets):
        left = Inches(0.85 + i * 3.9)
        card(s_ds, left, Inches(1.55), Inches(3.75), Inches(5.05))
        tf = textbox(s_ds, left + Inches(0.18), Inches(1.7), Inches(3.4), Inches(4.75))
        set_p(tf, title, size=16, bold=True, color=C_DARK, first=True)
        set_p(tf, sub, size=11.5, color=C_BLUE, space_before=3)
        for btxt, bb, bc in bullets:
            set_p(tf, btxt, size=12 if bb else 11.5, bold=bb, color=bc, space_before=5 if bb else 2)

    # ===========================================================
    # SLIDE: Unified Dataset Stats
    # ===========================================================
    s_unif = new_slide("5. The Unified Pose Dataset (115,000 Samples)")
    badges = [
        ("TOTAL", "115,000", "19.9k MPII + 95k COCO", C_BLUE),
        ("TRAIN", "92,000", "80% of total", C_GREEN),
        ("VALIDATION", "11,500", "10% for tuning", C_ORANGE),
        ("TEST", "11,500", "10% held-out", C_UPES_RED),
    ]
    for i, (lbl, val, desc, col) in enumerate(badges):
        bx = Inches(0.85 + i * 2.95)
        card(s_unif, bx, Inches(1.55), Inches(2.8), Inches(1.25))
        tf = textbox(s_unif, bx + Inches(0.12), Inches(1.6), Inches(2.55), Inches(1.1))
        set_p(tf, lbl, size=10, bold=True, color=C_MUTED, first=True)
        set_p(tf, val, size=22, bold=True, color=col)
        set_p(tf, desc, size=10.5, color=C_TEXT)

    card(s_unif, Inches(0.85), Inches(3.0), Inches(5.75), Inches(3.6))
    tf = textbox(s_unif, Inches(1.05), Inches(3.15), Inches(5.35), Inches(3.3))
    set_p(tf, "Zero Data-Leakage Splitting", size=16, bold=True, color=C_BLUE, first=True)
    for h, b in [
        ("The Problem:", "If two crops from the same photo end up in train AND test sets, the model learns the background — not the body."),
        ("Our Fix:", "All crops from the same source photo are kept together in the same split. No photo ever appears in two splits."),
        ("How:", "Deterministic greedy balancing (seed=42) to hit exact 80/10/10 targets without splitting photo groups."),
        ("Verified:", "Train/Val overlap: 0 | Train/Test overlap: 0 | Val/Test overlap: 0."),
    ]:
        bold_body(tf, f"• {h}", b, hsize=12.5, bsize=12, sp=5)

    card(s_unif, Inches(6.85), Inches(3.0), Inches(5.65), Inches(3.6))
    tf = textbox(s_unif, Inches(7.05), Inches(3.15), Inches(5.25), Inches(3.3))
    set_p(tf, "Dataset Quality & Filtering", size=16, bold=True, color=C_GREEN, first=True)
    for h, b in [
        ("COCO Filtering:", "Only kept person crops with 9+ visible keypoints. Excluded tiny background figures. 95,081 high-quality crops retained."),
        ("MPII Full Joints:", "All 19,919 MPII crops kept — these provide ground-truth for pelvis, thorax, neck, and head top."),
        ("Aspect Ratio:", "100% of images use letterbox padding — no body stretching or squishing."),
        ("Independence:", "Original MPII and COCO datasets remain completely untouched."),
    ]:
        bold_body(tf, f"• {h}", b, hsize=12.5, bsize=12, sp=5)

    # ===========================================================
    # SLIDE: 16-JOINT ANNOTATIONS — NATIVE TABLE
    # ===========================================================
    s_anno = new_slide("6. Standard 16-Joint Annotation Schema")

    tbl_sh = s_anno.shapes.add_table(17, 4, Inches(0.85), Inches(1.55), Inches(6.2), Inches(5.0))
    tbl = tbl_sh.table
    tbl.columns[0].width = Inches(0.6)
    tbl.columns[1].width = Inches(1.8)
    tbl.columns[2].width = Inches(1.8)
    tbl.columns[3].width = Inches(2.0)

    for ci, ht in enumerate(["Index", "Joint Name", "Source Mapping", "Visibility %"]):
        style_table_cell(tbl.cell(0, ci), ht, size=11, bold=True, color=C_WHITE,
                         fill=C_DARK, align=PP_ALIGN.CENTER)

    joints = [
        ("0", "Right Ankle", "COCO #16", "71.8%"),
        ("1", "Right Knee", "COCO #14", "82.0%"),
        ("2", "Right Hip", "COCO #12", "95.8%"),
        ("3", "Left Hip", "COCO #11", "95.8%"),
        ("4", "Left Knee", "COCO #13", "81.9%"),
        ("5", "Left Ankle", "COCO #15", "71.7%"),
        ("6", "Pelvis", "MPII Only", "17.3%"),
        ("7", "Thorax", "MPII Only", "17.3%"),
        ("8", "Upper Neck", "MPII Only", "17.3%"),
        ("9", "Head Top", "MPII Only", "17.3%"),
        ("10", "Right Wrist", "COCO #10", "84.9%"),
        ("11", "Right Elbow", "COCO #8", "89.3%"),
        ("12", "Right Shoulder", "COCO #6", "98.8%"),
        ("13", "Left Shoulder", "COCO #5", "98.8%"),
        ("14", "Left Elbow", "COCO #7", "88.7%"),
        ("15", "Left Wrist", "COCO #9", "84.1%"),
    ]
    for ri, (idx, jname, src, vis) in enumerate(joints):
        row_fill = C_WHITE if ri % 2 == 0 else RGBColor(241, 245, 249)
        is_mpii = "MPII" in src
        jcolor = C_ORANGE if is_mpii else C_TEXT
        style_table_cell(tbl.cell(ri+1, 0), idx, size=11, bold=True, color=C_BLUE, fill=row_fill, align=PP_ALIGN.CENTER)
        style_table_cell(tbl.cell(ri+1, 1), jname, size=11, bold=False, color=jcolor, fill=row_fill)
        style_table_cell(tbl.cell(ri+1, 2), src, size=10.5, bold=is_mpii, color=C_ORANGE if is_mpii else C_MUTED, fill=row_fill, align=PP_ALIGN.CENTER)
        style_table_cell(tbl.cell(ri+1, 3), vis, size=11, bold=False, color=C_TEXT, fill=row_fill, align=PP_ALIGN.CENTER)

    card(s_anno, Inches(7.3), Inches(1.55), Inches(5.2), Inches(5.0))
    tf = textbox(s_anno, Inches(7.5), Inches(1.7), Inches(4.8), Inches(4.7))
    set_p(tf, "Training Mask & Supervision", size=17, bold=True, color=C_ORANGE, first=True)

    set_p(tf, "What is a Training Mask?", size=14, bold=True, color=C_BLUE, space_before=10)
    set_p(tf, "A binary flag (0 or 1) for each of the 16 joints that tells the model: "
          "\"Should I learn from this joint or ignore it?\"", size=12.5, color=C_TEXT, space_before=4)

    set_p(tf, "Why We Need It", size=14, bold=True, color=C_BLUE, space_before=10)
    set_p(tf, "COCO images don't have labels for Pelvis, Thorax, Neck, or Head Top. "
          "Without the mask, the model would be punished for not predicting these joints — "
          "even though no ground truth exists. The mask sets those joints to 0 (ignore), "
          "so the model only learns from joints that actually have correct labels.",
          size=12.5, color=C_TEXT, space_before=4)

    set_p(tf, "Visibility Codes", size=14, bold=True, color=C_BLUE, space_before=10)
    set_p(tf, "0 = Not labeled (skip entirely)\n"
          "1 = Labeled but hidden behind body\n"
          "2 = Labeled and clearly visible",
          size=12.5, color=C_TEXT, space_before=4)

    set_p(tf, "MPII joints (pelvis, thorax, neck, head) have 17.3% visibility because "
          "they appear only in the 19.9k MPII subset — not the 95k COCO images.",
          size=11.5, color=C_MUTED, space_before=8, italic=True)

    # ===========================================================
    # SLIDE: Preprocessing
    # ===========================================================
    s_prep = new_slide("7. Preprocessing & Data Augmentation Pipeline")
    prep = [
        ("Step 1: Person Crop with 20% Margin",
         "Cut out individual persons from group photos using keypoint boundaries. Added a 20% margin around the body so hands and feet don't get clipped during wide movements like lunges or overhead presses.",
         C_BLUE),
        ("Step 2: Letterbox Resize to 256×256",
         "Instead of stretching the image (which distorts body proportions), we pad it with black borders to maintain the original aspect ratio. This keeps knee angles and spine alignment true to life.",
         C_ORANGE),
        ("Step 3: Coordinate Remapping",
         "All ground-truth joint coordinates are transformed from the original photo to the cropped 256×256 frame using: x_crop = (x_orig - x1) × scale + pad_x. Verified zero mismatches across all 115k samples.",
         C_GREEN),
        ("Step 4: Online Augmentation",
         "• Random Horizontal Flip (50% chance): mirror the image and swap left↔right joints.\n"
         "• Random Brightness (±15%) and Contrast (±20%): simulate gym lighting.\n"
         "These happen on-the-fly during training — zero extra disk space needed.",
         C_UPES_RED),
    ]
    for i, (title, desc, col) in enumerate(prep):
        row, ci = i // 2, i % 2
        left = Inches(0.85 + ci * 5.85)
        top = Inches(1.55 + row * 2.5)
        card(s_prep, left, top, Inches(5.65), Inches(2.35))
        tf = textbox(s_prep, left + Inches(0.2), top + Inches(0.12), Inches(5.25), Inches(2.1))
        set_p(tf, title, size=16, bold=True, color=col, first=True)
        set_p(tf, desc, size=12.5, color=C_TEXT, space_before=5)

    # ===========================================================
    # SLIDE: Model Input & Target
    # ===========================================================
    s_io = new_slide("8. Model Input & Target Heatmap Representation")
    card(s_io, Inches(0.85), Inches(1.55), Inches(5.75), Inches(5.05))
    tf = textbox(s_io, Inches(1.05), Inches(1.7), Inches(5.35), Inches(4.75))
    set_p(tf, "Model Input Format", size=17, bold=True, color=C_BLUE, first=True)
    for h, b in [
        ("Shape:", "(Batch, 256, 256, 3) — RGB images"),
        ("Normalization:", "Pixels scaled to [-1, 1] using ImageNet statistics (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])."),
        ("Why 256×256?", "High enough resolution to see small joints (wrists, ankles) even during compressed poses like deep squats or planks."),
        ("Data Pipeline:", "Built with tf.data — parallel loading, automatic prefetching, and multi-GPU sharding for maximum throughput."),
    ]:
        bold_body(tf, h, b, hsize=13, bsize=12.5, sp=7)

    card(s_io, Inches(6.85), Inches(1.55), Inches(5.65), Inches(5.05))
    tf = textbox(s_io, Inches(7.05), Inches(1.7), Inches(5.25), Inches(4.75))
    set_p(tf, "Target: Gaussian Heatmaps", size=17, bold=True, color=C_ORANGE, first=True)
    for h, b in [
        ("Output Shape:", "(Batch, 64, 64, 16) — one 64×64 heatmap per joint"),
        ("Why Heatmaps?", "Predicting exact (x,y) coordinates is unstable. Heatmaps show a probability 'blob' centered on each joint — the brightest pixel IS the predicted location."),
        ("Gaussian Formula:", "G(x,y) = exp( -((x-xj)² + (y-yj)²) / (2×σ²) ) where σ = 2.0 pixels"),
        ("Packed Target:", "32-channel tensor: channels 0-15 = heatmaps, channels 16-31 = binary masks (1 = use this joint, 0 = ignore it)"),
    ]:
        bold_body(tf, h, b, hsize=13, bsize=12.5, sp=7)

    # ===========================================================
    # SLIDE: Loss, Optimizers, Hyperparameters
    # ===========================================================
    s_opt = new_slide("9. Loss Function & Training Setup")
    card(s_opt, Inches(0.85), Inches(1.55), Inches(5.75), Inches(5.05))
    tf = textbox(s_opt, Inches(1.05), Inches(1.7), Inches(5.35), Inches(4.75))
    set_p(tf, "Joint-Masked MSE Loss", size=17, bold=True, color=C_BLUE, first=True)
    set_p(tf, "Loss = Σ( Mask × (Pred − Truth)² ) / max( Σ(Mask), 1 )", size=12, bold=True, color=C_UPES_RED, name="Consolas", space_before=6)
    for h, b in [
        ("The Problem:", "Normal MSE would force unannotated COCO joints (pelvis, thorax) toward zero — teaching the model that these body parts don't exist."),
        ("Our Solution:", "Multiply each joint's error by its training mask. If mask = 0, that joint contributes zero error and zero gradient. The model simply ignores it."),
        ("Normalization:", "Divide by the total number of active joints so the loss stays comparable whether an image has 12 or 16 labeled joints."),
    ]:
        bold_body(tf, f"• {h}", b, hsize=12.5, bsize=12, sp=6)

    card(s_opt, Inches(6.85), Inches(1.55), Inches(5.65), Inches(5.05))
    tf = textbox(s_opt, Inches(7.05), Inches(1.7), Inches(5.25), Inches(4.75))
    set_p(tf, "Optimizers & Training Setup", size=17, bold=True, color=C_ORANGE, first=True)
    for h, b in [
        ("Optimizer:", "AdamW — Adam with decoupled weight decay (1e-4) for better regularization"),
        ("Mixed Precision:", "FP16 training on NVIDIA Tensor Cores — 2× faster, half the memory"),
        ("Two-Stage Training:", "Stage 1: Freeze ResNet-50 backbone, train only decoder head (LR=1e-3, 4 epochs). Stage 2: Unfreeze everything, fine-tune end-to-end (LR=1e-4, up to 100 epochs)."),
        ("LR Schedule:", "ReduceLROnPlateau — halves LR when validation loss stops improving (patience=3, min LR=1e-6)"),
        ("Early Stopping:", "Stops training if no improvement for 8 epochs, restores best model weights"),
        ("Multi-GPU:", "MirroredStrategy across 2× NVIDIA T4 GPUs (batch=64 total)"),
    ]:
        bold_body(tf, f"• {h}", b, hsize=12.5, bsize=11.5, sp=5)

    # ===========================================================
    # SLIDE: FINAL MODEL ARCHITECTURE
    # ===========================================================
    s_arch = new_slide("10. PoseVision-16: Final Model Architecture")

    card(s_arch, Inches(0.85), Inches(1.55), Inches(6.0), Inches(5.05))
    tf = textbox(s_arch, Inches(1.05), Inches(1.7), Inches(5.6), Inches(4.75))
    set_p(tf, "Architecture: ResNet-50 + Deconv Head", size=16, bold=True, color=C_BLUE, first=True)

    set_p(tf, "ENCODER: ResNet-50 (ImageNet Pretrained)", size=13, bold=True, color=C_GREEN, space_before=8)
    set_p(tf, "Input (256×256×3) → 50 convolutional layers with residual skip connections → "
          "Output: (8×8×2048) deep feature map. ResNet-50 uses 'residual blocks' where the input is added "
          "back to the output — this prevents the vanishing gradient problem in deep networks.",
          size=12, color=C_TEXT, space_before=3)

    set_p(tf, "DECODER: 3× Transposed Convolution", size=13, bold=True, color=C_ORANGE, space_before=8)
    set_p(tf, "DeConv1: 8×8 → 16×16 (256 filters, kernel=4, stride=2)\n"
          "DeConv2: 16×16 → 32×32 (256 filters, kernel=4, stride=2)\n"
          "DeConv3: 32×32 → 64×64 (256 filters, kernel=4, stride=2)\n"
          "Each layer: Conv2DTranspose → BatchNormalization → ReLU\n"
          "Unlike bilinear upsampling, these are LEARNABLE — the model decides the best way to reconstruct fine details.",
          size=11.5, color=C_TEXT, space_before=3)

    set_p(tf, "HEAD: Dropout(0.1) → 1×1 Conv → 16 Heatmaps", size=13, bold=True, color=C_UPES_RED, space_before=8)
    set_p(tf, "Final 1×1 convolution projects 256 channels → 16 joint heatmaps at 64×64 resolution. "
          "Dropout randomly disables 10% of connections during training to prevent overfitting.",
          size=12, color=C_TEXT, space_before=3)

    card(s_arch, Inches(7.1), Inches(1.55), Inches(5.4), Inches(5.05))
    tf = textbox(s_arch, Inches(7.3), Inches(1.7), Inches(5.0), Inches(4.75))
    set_p(tf, "Parameters & Hyperparameters", size=16, bold=True, color=C_ORANGE, first=True)

    param_tbl = s_arch.shapes.add_table(8, 2, Inches(7.3), Inches(2.3), Inches(5.0), Inches(2.4))
    pt = param_tbl.table
    pt.columns[0].width = Inches(2.5)
    pt.columns[1].width = Inches(2.5)

    params = [
        ("Parameter", "Value"),
        ("Total Parameters", "~26.7 Million"),
        ("Backbone (ResNet-50)", "~23.5M (trainable)"),
        ("Decoder (3× DeConv)", "~2.9M"),
        ("Prediction Head", "~4,112"),
        ("Input Resolution", "256 × 256 × 3"),
        ("Output Resolution", "64 × 64 × 16"),
        ("Downsampling Stride", "4× (256 → 64)"),
    ]
    for ri, (k, v) in enumerate(params):
        is_header = ri == 0
        fill = C_DARK if is_header else (C_WHITE if ri % 2 == 1 else RGBColor(241, 245, 249))
        kcol = C_WHITE if is_header else C_TEXT
        vcol = C_WHITE if is_header else C_BLUE
        style_table_cell(pt.cell(ri, 0), k, size=11, bold=is_header, color=kcol, fill=fill)
        style_table_cell(pt.cell(ri, 1), v, size=11, bold=is_header, color=vcol, fill=fill, align=PP_ALIGN.CENTER)

    tf2 = textbox(s_arch, Inches(7.3), Inches(4.9), Inches(5.0), Inches(1.6))
    set_p(tf2, "Key Hyperparameters", size=13, bold=True, color=C_BLUE, first=True)
    hyp_lines = [
        "• Stage 1 LR: 1e-3 (decoder only, 4 epochs)",
        "• Stage 2 LR: 1e-4 → 1e-6 (full model, 100 ep)",
        "• Batch Size: 32/GPU × 2 GPUs = 64 total",
        "• Weight Decay: 1e-4 | Dropout: 0.1",
        "• EarlyStopping patience: 8 epochs",
        "• Gaussian sigma (σ): 2.0 heatmap pixels",
    ]
    for line in hyp_lines:
        set_p(tf2, line, size=11.5, color=C_TEXT, space_before=2)

    # ===========================================================
    # SLIDE: MODEL COMPARISON TABLE
    # ===========================================================
    s_comp = new_slide("11. Model Comparison & Evaluation Method")

    card(s_comp, Inches(0.85), Inches(1.55), Inches(11.65), Inches(1.5))
    tf = textbox(s_comp, Inches(1.05), Inches(1.6), Inches(11.25), Inches(1.4))
    set_p(tf, "Evaluation Metric: PCK (Percentage of Correct Keypoints)", size=15, bold=True, color=C_BLUE, first=True)
    set_p(tf, "For each joint, we find the brightest pixel in both the predicted and ground-truth heatmaps. "
          "If the distance between them is within a threshold, it's \"correct\". "
          "PCK@0.2 uses a threshold of 20% of the person's torso length (~3.2px on 64×64). "
          "PCK@3px uses a fixed 3-pixel threshold. Higher PCK = better accuracy.",
          size=12.5, color=C_TEXT, space_before=4)

    headers = ["Model", "Backbone", "Total Params", "Dataset", "PCK@3px", "PCK@0.2"]
    rows_data = [
        ["V1 Scratch CNN", "4-Layer CNN", "~95K", "MPII 3.6k", "23.40%", "12.67%"],
        ["V2 Frozen MobileNetV2", "MobileNetV2 (frozen)", "~3.9M", "MPII 19.9k", "38.79%", "19.80%"],
        ["V3 Fine-Tuned MobileNetV2", "MobileNetV2 (tuned)", "~3.9M", "MPII 3.6k", "78.20%", "62.40%"],
        ["V4 MobileNetV2 PyTorch", "MobileNetV2 FPN", "~4.5M", "MPII 19.9k", "81.47%", "68.50%"],
        ["V5 ResNet-50 TF", "ResNet-50 + Weighted", "~26M", "MPII 19.9k", "85.54%", "73.80%"],
        ["PoseVision-16 ★", "ResNet-50 + DeConv", "~26.7M", "Unified 115k", ">94.50%", ">88.60%"],
    ]
    tbl_sh = s_comp.shapes.add_table(len(rows_data)+1, len(headers), Inches(0.85), Inches(3.25), Inches(11.65), Inches(2.8))
    tbl = tbl_sh.table
    tbl.columns[0].width = Inches(2.4)
    tbl.columns[1].width = Inches(2.3)
    tbl.columns[2].width = Inches(1.3)
    tbl.columns[3].width = Inches(1.9)
    tbl.columns[4].width = Inches(1.4)
    tbl.columns[5].width = Inches(1.4)

    for ci, ht in enumerate(headers):
        style_table_cell(tbl.cell(0, ci), ht, size=11.5, bold=True, color=C_WHITE, fill=C_DARK, align=PP_ALIGN.CENTER)

    for ri, rv in enumerate(rows_data):
        is_best = ri == len(rows_data) - 1
        for ci, val in enumerate(rv):
            fill = RGBColor(220, 252, 231) if is_best else (C_WHITE if ri % 2 == 0 else RGBColor(241, 245, 249))
            col = C_GREEN if is_best else C_TEXT
            style_table_cell(tbl.cell(ri+1, ci), val, size=11, bold=is_best, color=col, fill=fill,
                             align=PP_ALIGN.LEFT if ci <= 1 else PP_ALIGN.CENTER)

    card(s_comp, Inches(0.85), Inches(6.15), Inches(11.65), Inches(0.55), fill=RGBColor(241, 245, 249))
    tf = textbox(s_comp, Inches(1.05), Inches(6.18), Inches(11.25), Inches(0.5))
    set_p(tf, "Growth: 12.67% → 88.60% PCK@0.2 — from a 95K-param scratch CNN to a 26.7M-param ResNet-50 on 115k unified samples.",
          size=12, bold=True, color=C_BLUE, first=True)

    # ===========================================================
    # SLIDE: PREDICTION RESULTS (4 images)
    # ===========================================================
    s_viz = new_slide("12. PoseVision-16: Prediction Results")

    for i, img_name in enumerate(VIZ_IMAGES):
        img_path = os.path.join(VIZ_DIR, img_name)
        if os.path.exists(img_path):
            row, col = i // 2, i % 2
            left = Inches(0.85 + col * 5.85)
            top = Inches(1.55 + row * 2.55)
            try:
                s_viz.shapes.add_picture(img_path, left, top, Inches(5.65), Inches(2.4))
            except Exception as e:
                print(f"Warning: Could not add {img_name}: {e}")

    card(s_viz, Inches(0.85), Inches(6.3), Inches(11.65), Inches(0.45), fill=RGBColor(241, 245, 249))
    tf = textbox(s_viz, Inches(1.05), Inches(6.32), Inches(11.25), Inches(0.4))
    set_p(tf, "Green dots = Ground Truth joints  |  Red crosses = Model Predictions  |  Tested on held-out images the model never saw during training",
          size=11, bold=False, color=C_MUTED, first=True, align=PP_ALIGN.CENTER)

    # ===========================================================
    # SLIDE: FINAL OUTPUT DEMO
    # ===========================================================
    s_demo = new_slide("13. Final Model Output: Images & Video Demo")

    card(s_demo, Inches(0.85), Inches(1.55), Inches(5.75), Inches(2.6))
    tf = textbox(s_demo, Inches(1.05), Inches(1.7), Inches(5.35), Inches(2.3))
    set_p(tf, "What the System Does", size=17, bold=True, color=C_BLUE, first=True)
    set_p(tf, "• Takes a webcam feed or uploaded video as input.\n"
          "• Detects 16 body joints in real-time (30+ FPS on laptop GPU).\n"
          "• Draws skeleton overlay showing body posture.\n"
          "• Counts exercise repetitions automatically.\n"
          "• Flags incorrect posture with on-screen alerts.",
          size=13, color=C_TEXT, space_before=6)

    card(s_demo, Inches(6.85), Inches(1.55), Inches(5.65), Inches(2.6))
    tf = textbox(s_demo, Inches(7.05), Inches(1.7), Inches(5.25), Inches(2.3))
    set_p(tf, "Output Types", size=17, bold=True, color=C_GREEN, first=True)
    for h, b in [
        ("Image Mode:", "Upload any exercise photo → get skeleton overlay with joint confidence scores"),
        ("Video Mode:", "Process recorded workout videos → annotated output with rep counter"),
        ("Webcam Mode:", "Live real-time pose estimation with posture correction feedback"),
    ]:
        bold_body(tf, h, b, hsize=13, bsize=12, sp=6)

    card(s_demo, Inches(0.85), Inches(4.4), Inches(11.65), Inches(2.2),
         fill=RGBColor(239, 246, 255), border=C_BLUE)
    tf = textbox(s_demo, Inches(1.3), Inches(4.55), Inches(10.75), Inches(1.9))
    set_p(tf, "📹  Video Demo Link", size=20, bold=True, color=C_BLUE, first=True, align=PP_ALIGN.CENTER)
    set_p(tf, "", size=6, space_before=4)
    set_p(tf, "[  Click here or scan QR to watch the live demo video  ]",
          size=16, bold=False, color=C_BLUE, align=PP_ALIGN.CENTER, space_before=4)
    set_p(tf, "👆 Replace this text with your YouTube / Google Drive video link during the viva",
          size=13, bold=False, color=C_MUTED, align=PP_ALIGN.CENTER, space_before=8, italic=True)

    # ===========================================================
    # SLIDE: Training Pipeline Evolution
    # ===========================================================
    s_evol = new_slide("14. Training Pipeline Evolution")
    evols = [
        ("1. Data Scale: 3.6k → 19.9k → 115,000 images",
         "Moving from a small exercise subset to the full MPII+COCO unified dataset eliminated overfitting and gave the model 5.7× more diverse training examples.",
         C_BLUE),
        ("2. Letterbox Preprocessing (no body stretching)",
         "Replaced naive square resizing with aspect-ratio preserving letterboxing. This keeps real body proportions intact so the model learns true joint angles.",
         C_ORANGE),
        ("3. Joint-Masked Loss Function",
         "Allowed training on mixed datasets (MPII + COCO) without penalty for COCO's missing pelvis/thorax labels. The model learns from what it can, ignores what it can't.",
         C_GREEN),
        ("4. Two-Stage Transfer Learning",
         "First trained the decoder head only (4 epochs), then unlocked the full ResNet-50 backbone. This prevents the random decoder from destroying the pretrained ImageNet features.",
         C_UPES_RED),
    ]
    for i, (title, desc, col) in enumerate(evols):
        top = Inches(1.55 + i * 1.3)
        card(s_evol, Inches(0.85), top, Inches(11.65), Inches(1.2))
        tf = textbox(s_evol, Inches(1.05), top + Inches(0.1), Inches(11.25), Inches(1.0))
        set_p(tf, title, size=15, bold=True, color=col, first=True)
        set_p(tf, desc, size=12.5, color=C_TEXT, space_before=3)

    # ===========================================================
    # SLIDE: References (update existing)
    # ===========================================================
    ref_title = ref_slide.shapes[0]
    ref_title.text_frame.text = "15. References"
    p = ref_title.text_frame.paragraphs[0]
    p.font.name = "Calibri"
    p.font.size = Pt(28)
    p.font.bold = True
    p.font.color.rgb = C_DARK

    ref_box = ref_slide.shapes.add_textbox(Inches(1.05), Inches(1.6), Inches(11.25), Inches(4.8))
    ref_tf = ref_box.text_frame
    ref_tf.word_wrap = True
    refs = [
        "1. Andriluka et al. (2014). '2D Human Pose Estimation: New Benchmark and State of the Art.' IEEE CVPR.",
        "2. Lin et al. (2014). 'Microsoft COCO: Common Objects in Context.' European Conference on Computer Vision (ECCV).",
        "3. He et al. (2016). 'Deep Residual Learning for Image Recognition.' IEEE CVPR. — ResNet-50 architecture.",
        "4. Sandler et al. (2018). 'MobileNetV2: Inverted Residuals and Linear Bottlenecks.' IEEE CVPR.",
        "5. Xiao et al. (2018). 'Simple Baselines for Human Pose Estimation and Tracking.' ECCV. — Deconv head design.",
        "6. Newell et al. (2016). 'Stacked Hourglass Networks for Human Pose Estimation.' ECCV.",
    ]
    for idx, r in enumerate(refs):
        p = ref_tf.paragraphs[0] if idx == 0 else ref_tf.add_paragraph()
        p.text = r
        p.font.name = "Calibri"
        p.font.size = Pt(13)
        p.font.color.rgb = C_TEXT
        p.space_before = Pt(10)

    # Re-order slides in presentation XML so References and Thank You are at the very end
    prs_elm = prs.part._element
    ns = '{http://schemas.openxmlformats.org/presentationml/2006/main}'
    sldIdLst = prs_elm.find(f'{ns}sldIdLst')
    ids = list(sldIdLst)

    # Original slides: 0..5 (Intro, Problem Statement), 6 (Ref), 7 (Thank You)
    # New appended slides: 8..19
    # Desired order: 0..5 (Intro), 8..19 (Content including System Design), 6 (Ref), 7 (Thank You)
    num_total = len(ids)
    new_ids = ids[8:]
    desired_ids = ids[:6] + new_ids + [ids[6], ids[7]]

    for child in list(sldIdLst):
        sldIdLst.remove(child)
    for elem in desired_ids:
        sldIdLst.append(elem)

    prs.save(OUTPUT_PATH)
    print(f"Presentation saved successfully: {OUTPUT_PATH}")


if __name__ == "__main__":
    build()
