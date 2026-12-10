"""
Unified Detailed Project Report Presentation Builder
FitnessVision: AI Exercise Posture Analysis System (BCA Sem 5 Minor Project)
Generates: AI_Exercise_Posture_Analysis_System_Detailed_Report.pptx

Key Guarantees:
 1. Built from the official UPES template so EVERY slide shares one cohesive theme.
 2. Zero redundancy: duplicate intros, objectives, methodology, and biomechanics slides merged cleanly.
 3. Plain, human-readable explanations with minimal jargon while preserving technical accuracy.
 4. Ideal academic + engineering report sequence (29 slides total).
 5. Includes all 5 uploaded live web-app output screenshots + all 4 biomechanics diagrams +
    4 training-phase progression plots + 4 PoseVision-16 held-out test results.
"""

import os
from PIL import Image as PILImage
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE

TEMPLATE_PATH = r"C:\Users\Shahid Khan\.gemini\antigravity\brain\486c922e-a32b-4bb1-89fa-855cabdbaf06\.user_uploaded\media_1796056491578_32f3ada6.pptx"
OUTPUT_PATH = r"C:\FitnessVision\AI_Exercise_Posture_Analysis_System_Detailed_Report.pptx"

UPLOADED_DIR = r"C:\Users\Shahid Khan\.gemini\antigravity\brain\486c922e-a32b-4bb1-89fa-855cabdbaf06\.user_uploaded"
DIAGRAM_DIR = r"C:\Users\Shahid Khan\.gemini\antigravity\brain\486c922e-a32b-4bb1-89fa-855cabdbaf06\scratch\extracted_diagrams"

# 5 Live Web-App Bodyweight Squat Screenshots (chronological workout sequence)
LIVE_APP_IMGS = {
    "standing_ready": os.path.join(UPLOADED_DIR, "media_1796589306881_a8c53124.jpg"),
    "descending": os.path.join(UPLOADED_DIR, "media_1796589278470_40c24f7e.jpg"),
    "deep_bottom": os.path.join(UPLOADED_DIR, "media_1796589344060_eaed205a.jpg"),
    "rep_counted": os.path.join(UPLOADED_DIR, "media_1796589389801_7f3720b1.jpg"),
    "depth_prompt": os.path.join(UPLOADED_DIR, "media_1796589367144_88593206.jpg"),
}

# Clean Biomechanics & State Machine Diagrams
BIO_DIAGRAMS = {
    "skeleton": os.path.join(DIAGRAM_DIR, "slide34_pic6_Picture 11.png"),
    "squat_phases": os.path.join(DIAGRAM_DIR, "slide35_pic6_Picture 9.png"),
    "error_cases": os.path.join(DIAGRAM_DIR, "slide36_pic6_Picture 9.png"),
    "fsm_curve": os.path.join(DIAGRAM_DIR, "slide37_pic23_Picture 26.png"),
}

# Custom Deep Learning Visualizations
VIZ_PV16 = [
    r"C:\FitnessVision\training_phases\PoseVision_16_ResNet50_Unified\visualizations\sample_01_mpii_mpii_person_021377.png",
    r"C:\FitnessVision\training_phases\PoseVision_16_ResNet50_Unified\visualizations\sample_02_coco_coco_92592.png",
    r"C:\FitnessVision\training_phases\PoseVision_16_ResNet50_Unified\visualizations\sample_05_mpii_mpii_person_018090.png",
    r"C:\FitnessVision\training_phases\PoseVision_16_ResNet50_Unified\visualizations\sample_08_coco_coco_29749.png",
]

VIZ_PHASES = [
    ("Phase V1: Scratch CNN (12.67% PCK@0.2)", r"C:\FitnessVision\training_phases\V1_Scratch_CNN_MPII\visualizations\sample_1.png"),
    ("Phase V2: Frozen MobileNetV2 (19.80%)", r"C:\FitnessVision\training_phases\V2_Frozen_MobileNetV2_MPII\visualizations\prediction_01_person_012375.png"),
    ("Phase V3: Fine-Tuned MobileNetV2 (62.40%)", r"C:\FitnessVision\training_phases\V3_FineTuned_MobileNetV2_MPII\visualizations\v2_sample_01.png"),
    ("Phase V5: ResNet-50 TF (73.80%)", r"C:\FitnessVision\training_phases\V5_ResNet50_TF_MPII\visualizations\tf_sample_01.png"),
]

# Unified UPES Theme Color Palette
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
C_ROW_ALT = RGBColor(241, 245, 249)
C_BEST_BG = RGBColor(236, 253, 245)

FOOTER = "FitnessVision: AI Exercise Posture Analysis System | BCA Sem 5 Minor Project"


def footer(slide):
    tb = slide.shapes.add_textbox(Inches(3.2), Inches(6.88), Inches(6.9), Inches(0.38))
    p = tb.text_frame.paragraphs[0]
    p.text = FOOTER
    p.font.size = Pt(10.5)
    p.font.name = "Calibri"
    p.font.color.rgb = RGBColor(120, 120, 120)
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


def set_p(tf, text, size=13, bold=False, color=C_TEXT, name="Calibri", align=None, space_before=0, italic=False, first=False):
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


def bold_body(tf, head, body, hsize=12.5, bsize=12, hcol=C_TEXT, bcol=C_MUTED, sp=5):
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


def style_cell(cell, text, size=11, bold=False, color=C_TEXT, fill=None, align=PP_ALIGN.LEFT):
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
    cell.margin_top = Emu(32000)
    cell.margin_bottom = Emu(32000)
    cell.margin_left = Emu(68000)
    cell.margin_right = Emu(68000)


def add_picture_fit(slide, path, box_left, box_top, box_w, box_h):
    """Places an image centered within the given box while preserving exact aspect ratio."""
    if not os.path.exists(path):
        print(f"WARNING: Missing image {path}")
        return
    with PILImage.open(path) as im:
        iw, ih = im.size
    ratio = iw / ih
    bw = box_w
    bh = bw / ratio
    if bh > box_h:
        bh = box_h
        bw = bh * ratio
    left = box_left + (box_w - bw) / 2
    top = box_top + (box_h - bh) / 2
    slide.shapes.add_picture(path, left, top, width=bw, height=bh)


def style_slide_title(shape, title_text):
    shape.left = Inches(0.67)
    shape.top = Inches(0.30)
    shape.width = Inches(12.00)
    shape.height = Inches(1.00)
    shape.text_frame.text = title_text
    p = shape.text_frame.paragraphs[0]
    p.font.name = "Calibri"
    p.font.size = Pt(26)
    p.font.bold = True
    p.font.color.rgb = C_DARK


def normalize_template_footer(slide):
    for sh in slide.shapes:
        if sh.has_text_frame and ("<<Project Title>>" in sh.text_frame.text or "BCA Sem 5" in sh.text_frame.text or sh.name == "PlaceHolder 2" and sh.top > Inches(6.5)):
            sh.left = Inches(3.20)
            sh.top = Inches(6.88)
            sh.width = Inches(6.90)
            sh.height = Inches(0.38)
            sh.text_frame.text = FOOTER
            p = sh.text_frame.paragraphs[0]
            p.font.size = Pt(10.5)
            p.font.name = "Calibri"
            p.font.color.rgb = RGBColor(120, 120, 120)
            p.alignment = PP_ALIGN.CENTER


def delete_slide(prs, slide_index):
    """Removes a slide by 0-based index cleanly from presentation XML & relationships."""
    prs_elm = prs.part._element
    ns = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
    sldIdLst = prs_elm.find(f"{ns}sldIdLst")
    sldId = list(sldIdLst)[slide_index]
    rId = sldId.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
    sldIdLst.remove(sldId)
    prs.part.drop_rel(rId)


def build_report():
    prs = Presentation(TEMPLATE_PATH)

    # Update footer placeholders across existing template slides
    for sl in prs.slides:
        for sh in sl.shapes:
            if sh.has_text_frame and "<<Project Title>>" in sh.text_frame.text:
                sh.text_frame.text = FOOTER

    # -------------------------------------------------------------------------
    # SLIDE 2: Update Title & Project Team Details (Shahid, Gaurav, Akshat, Dr. Prateek)
    # -------------------------------------------------------------------------
    s2 = prs.slides[1]
    for sh in s2.shapes:
        if not sh.has_text_frame:
            continue
        txt = sh.text_frame.text
        if "Synopsis Presentation" in txt:
            tf = sh.text_frame
            tf.text = ""
            set_p(tf, "Minor Project Report", size=40, bold=True, color=C_DARK, first=True)
            set_p(tf, "\xa0", size=14, color=C_DARK)
            set_p(tf, "AI Exercise Posture Analysis System", size=34, bold=True, color=C_UPES_RED)
        elif "Presented By" in txt:
            tf = sh.text_frame
            tf.text = ""
            set_p(tf, "Presented By:", size=22, bold=True, color=C_DARK, first=True)
            set_p(tf, "Shahid Khan                          590018782", size=20, bold=True, color=C_TEXT, space_before=4)
            set_p(tf, "Gaurav Joshi                          590014706", size=20, bold=True, color=C_TEXT, space_before=2)
            set_p(tf, "Akshat Raj                              590016798", size=20, bold=True, color=C_TEXT, space_before=2)
            set_p(tf, "Mentor:", size=22, bold=True, color=C_DARK, space_before=14)
            set_p(tf, "Dr. Prateek Raj Gautam", size=20, bold=True, color=C_BLUE, space_before=4)
            set_p(tf, "School of Computer Science | UPES", size=18, bold=True, color=C_MUTED, space_before=4)

    # Keep References (idx 6) and Thank You (idx 7) intact; delete duplicate Intro slide (idx 4) later
    # First get layout and build all new content slides cleanly
    content_layout = prs.slide_masters[4].slide_layouts[0]

    def new_slide(title):
        s = prs.slides.add_slide(content_layout)
        style_slide_title(s.shapes[0], title)
        s.shapes[1].text_frame.text = ""
        footer(s)
        return s

    # -------------------------------------------------------------------------
    # SLIDE 3: TABLE OF CONTENTS (Matches the Exact 24 Report Sections)
    # -------------------------------------------------------------------------
    s3 = prs.slides[2]
    style_slide_title(s3.shapes[0], "Table of Contents")
    normalize_template_footer(s3)
    for sh in list(s3.shapes):
        if sh.name == "Rectangle 1":
            sh._element.getparent().remove(sh._element)

    toc_left = [
        ("I. PROJECT FOUNDATIONS", [
            "1. Introduction & Background",
            "2. Problem Statement & Objectives",
            "3. Literature Review: Exercise Systems",
            "4. Literature Review: Pose Models & Gap",
            "5. System Design & End-to-End Flow",
        ]),
        ("II. DATASET & CUSTOM MODEL RESEARCH", [
            "6. Datasets: MPII, COCO & Unified 115k",
            "7. 16-Joint Skeleton & Training Mask",
            "8. Image Preprocessing & Heatmaps",
            "9. Custom Training Evolution: V1 to V5",
            "10. Final Deep Model: PoseVision-16",
            "11. Layers, Parameters & Settings",
            "12. Accuracy Metric (PCK) & Comparison",
        ]),
    ]
    toc_right = [
        ("III. VISUAL RESULTS & BIOMECHANICS", [
            "13. Per-Joint Accuracy Breakdown",
            "14. Phase Progression Visuals (V1-V5)",
            "15. PoseVision-16 Held-Out Test Results",
            "16. Keypoint Selection & Joint Angles",
            "17. Squat Form Rules & Thresholds",
            "18. Posture Error Detection Cues",
            "19. Repetition Counter & Phase Rules",
        ]),
        ("IV. WEB APP, LIVE OUTPUT & FINDINGS", [
            "20. Web App, Frontend & Voice Coaching",
            "21. Live Output: Real-Time Squat Tracking",
            "22. Live Output: Reps, Feedback & Demo",
            "23. Speed (FPS), Experiments & Limitations",
            "24. References & Conclusion",
        ]),
    ]

    for col_idx, groups in enumerate([toc_left, toc_right]):
        cx = Inches(0.85 + col_idx * 5.85)
        card(s3, cx, Inches(1.50), Inches(5.65), Inches(5.20))
        tf = textbox(s3, cx + Inches(0.20), Inches(1.62), Inches(5.25), Inches(4.95))
        first_g = True
        for hdr, items in groups:
            set_p(tf, hdr, size=13.5, bold=True, color=C_BLUE, space_before=0 if first_g else 10, first=first_g)
            first_g = False
            for item in items:
                set_p(tf, f"  • {item}", size=11.5, color=C_TEXT, space_before=2.5)

    # -------------------------------------------------------------------------
    # SLIDE 4 (Template idx 3): 1. Introduction & Background (Merged cleanly)
    # -------------------------------------------------------------------------
    s4 = prs.slides[3]
    style_slide_title(s4.shapes[0], "1. Introduction & Background")
    s4.shapes[1].text_frame.text = ""
    normalize_template_footer(s4)

    intro_cards = [
        ("Why Exercise Form Matters",
         "Regular workouts improve strength and health, yet most people exercise at home without a trainer. Performing movements like squats or bicep curls with poor posture reduces training benefits and increases the risk of knee, lower-back, or shoulder strain.",
         C_BLUE),
        ("How AI Vision Helps",
         "Modern Computer Vision tracks human joints directly from a normal laptop or phone camera — no wearable sensors, depth cameras, or gym equipment required. Measuring joint angles frame-by-frame gives immediate guidance just like a personal coach.",
         C_GREEN),
        ("What FitnessVision Delivers",
         "FitnessVision combines a live browser-based workout assistant (supporting Bodyweight Squats and Bicep Curls with real-time rep counting and voice cues) alongside PoseVision-16, our custom 16-joint deep pose model trained on 115,000 images.",
         C_ORANGE),
    ]
    for i, (head, body, col) in enumerate(intro_cards):
        bx = Inches(0.85 + i * 3.92)
        card(s4, bx, Inches(1.55), Inches(3.75), Inches(4.95))
        tf = textbox(s4, bx + Inches(0.18), Inches(1.72), Inches(3.40), Inches(4.60))
        set_p(tf, head, size=16.5, bold=True, color=col, first=True)
        set_p(tf, body, size=13, color=C_TEXT, space_before=10)

    # -------------------------------------------------------------------------
    # SLIDE 5 (Template idx 5): 2. Problem Statement & Objectives (Merged cleanly)
    # -------------------------------------------------------------------------
    s6 = prs.slides[5]
    style_slide_title(s6.shapes[0], "2. Problem Statement & Project Objectives")
    s6.shapes[1].text_frame.text = ""
    normalize_template_footer(s6)

    ps_cards = [
        ("The Real-World Problem",
         "Home workout users have no easy way to verify squat depth, knee alignment, or back posture in real time. Hiring a trainer is costly, and recording videos to review later does not prevent bad reps while exercising.",
         C_UPES_RED),
        ("Technical Challenge in Pose Models",
         "Standard lightweight models often struggle when limbs overlap during deep squats, or omit spine/torso points (pelvis and chest center) needed to evaluate back alignment. Heavy accuracy-focused models are too slow for smooth laptop webcam use.",
         C_BLUE),
        ("Main Objective",
         "Build an accessible, web-based AI fitness assistant that works with a standard webcam to detect body landmarks, check exercise form in real time, count valid repetitions, and speak clear corrective guidance.",
         C_GREEN),
        ("Specific Project Goals",
         "• Track full-body movements smoothly via an ordinary RGB webcam.\n"
         "• Detect common squat & curl errors using clear geometric rules.\n"
         "• Count complete reps accurately while ignoring half-reps.\n"
         "• Train and benchmark a custom 16-joint pose model (PoseVision-16) on 115k samples.",
         C_ORANGE),
    ]
    for i, (head, body, hcol) in enumerate(ps_cards):
        row, col = i // 2, i % 2
        left = Inches(0.85 + col * 5.85)
        top = Inches(1.55 + row * 2.50)
        card(s6, left, top, Inches(5.65), Inches(2.35))
        tf = textbox(s6, left + Inches(0.20), top + Inches(0.12), Inches(5.25), Inches(2.12))
        set_p(tf, head, size=16.5, bold=True, color=hcol, first=True)
        set_p(tf, body, size=12.5, color=C_TEXT, space_before=5)

    # =========================================================================
    # NEW CONTENT SLIDES (all styled uniformly in UPES template)
    # =========================================================================

    # 3. Literature Review: Exercise Posture Systems
    s_lit1 = new_slide("3. Literature Review: Exercise & Posture Systems")
    lit1 = [
        ("Pose Estimation Surveys",
         "• Roggio et al. (2024): Reviewed OpenPose, MediaPipe, BlazePose, and HRNet in sports and rehab; stressed balancing accuracy with real-time speed.\n"
         "• Latyshev et al. (2024): Showed MediaPipe works well in practice, though certain occluded keypoints remain noisy.",
         C_BLUE),
        ("ML & Rule-Based Form Correction",
         "• Chen & Yang (2020), Raza et al. (2023): Used extracted body landmarks and angles for physiotherapy feedback.\n"
         "• Ko et al. (2024): Combined YOLOv5 + MediaPipe for squats, bench press, and deadlifts (MPED dataset).\n"
         "• Rao et al. (2025): MediaPipe + Bi-CGRU reached 96.1% squat accuracy, highlighting body-proportion scaling.",
         C_GREEN),
        ("Time-Series & Movement Tracking",
         "• Ullah et al. (2025): Applied MediaPipe + DTW / cross-correlation to track angle curves and count reps.\n"
         "• Lienardi & Tanuwijaya (2025): Paired YOLO11 pose keypoints with LSTM to score weightlifting movement sequences.",
         C_ORANGE),
        ("Large Datasets & On-Device AI",
         "• Yin et al. (2026): Introduced the FLEX dataset (7,512 exercise recordings with 3D pose & expert labels).\n"
         "• Heo et al. (2026): Clinically validated on-device AI pose estimation for real-time home exercise monitoring.",
         C_UPES_RED),
    ]
    for i, (head, body, col) in enumerate(lit1):
        row, ci = i // 2, i % 2
        card(s_lit1, Inches(0.85 + ci * 5.85), Inches(1.55 + row * 2.50), Inches(5.65), Inches(2.35))
        tf = textbox(s_lit1, Inches(1.05 + ci * 5.85), Inches(1.67 + row * 2.50), Inches(5.25), Inches(2.12))
        set_p(tf, head, size=15.5, bold=True, color=col, first=True)
        set_p(tf, body, size=11.5, color=C_TEXT, space_before=5)

    # 4. Literature Review: Pose Architectures & Research Gap
    s_lit2 = new_slide("4. Literature Review: Model Architectures & Research Gap")
    arch_lit = [
        ("Direct Coordinate Regression (DeepPose, 2014)", "Predicts (x, y) coordinates directly. Fast, but struggles badly when limbs overlap or get hidden.", C_MUTED),
        ("Stacked Hourglass (Newell et al., 2016)", "High accuracy using repeated heatmap refinement, but too heavy (~28M+ per stack) for smooth laptop webcams.", C_ORANGE),
        ("HRNet (Sun et al., 2019)", "Maintains high-res branches in parallel; accurate but high memory usage and slower frame rates on consumer GPUs.", C_BLUE),
        ("Simple Baselines (Xiao et al., 2018)", "ResNet backbone + 3 deconvolution layers. Clean design, easy to train, best balance of speed and >88% accuracy.", C_GREEN),
    ]
    for i, (title, desc, col) in enumerate(arch_lit):
        bx = Inches(0.85 + i * 2.95)
        card(s_lit2, bx, Inches(1.55), Inches(2.80), Inches(2.65), border=col)
        tf = textbox(s_lit2, bx + Inches(0.14), Inches(1.65), Inches(2.52), Inches(2.45))
        set_p(tf, title, size=13.5, bold=True, color=col, first=True)
        set_p(tf, desc, size=11.5, color=C_TEXT, space_before=6)

    card(s_lit2, Inches(0.85), Inches(4.40), Inches(11.65), Inches(2.20), fill=RGBColor(241, 245, 249), border=C_BLUE)
    tf_gap = textbox(s_lit2, Inches(1.08), Inches(4.52), Inches(11.20), Inches(1.98))
    set_p(tf_gap, "Research Gap & How FitnessVision Bridges It", size=16, bold=True, color=C_BLUE, first=True)
    set_p(tf_gap, "Many prior works rely on extra black-box posture classifiers that say \"bad form\" without explaining why, or require heavy hardware. "
          "FitnessVision solves this with two complementary contributions:\n"
          "1. Live Web System: Uses clear geometric angle rules + phase state machines over a 16-joint skeleton in Django for instant, explainable visual & voice feedback.\n"
          "2. Custom Model Research (PoseVision-16): Trains a dedicated 16-joint ResNet-50 + Deconv model on 115,000 MPII+COCO images to include spine/pelvis joints.",
          size=12, color=C_TEXT, space_before=5)

    # 5. System Design & End-to-End Architecture
    s_sys = new_slide("5. System Design & End-to-End Flow")
    stages = [
        ("1. Camera Capture", "• Live webcam or video file\n• 30 FPS OpenCV stream\n• Converts BGR to RGB frames\n• Handles frame buffering", C_BLUE),
        ("2. Image Prep", "• Crops person with margin\n• Letterbox pads to 256×256\n• Keeps true body proportions\n• Normalizes color values", C_ORANGE),
        ("3. Joint Detection", "• Maps 16 standard body joints\n• Custom PoseVision-16 model\n• Live BlazePose web option\n• Smooths frame-to-frame jitter", C_GREEN),
        ("4. Rules & Coaching", "• Calculates knee/hip/elbow angles\n• Checks posture error thresholds\n• Counts complete reps safely\n• Shows HUD & speaks audio cues", C_UPES_RED),
    ]
    for i, (st, sb, sc) in enumerate(stages):
        bx = Inches(0.85 + i * 2.95)
        card(s_sys, bx, Inches(1.55), Inches(2.80), Inches(2.40), border=sc)
        tf = textbox(s_sys, bx + Inches(0.14), Inches(1.65), Inches(2.52), Inches(2.20))
        set_p(tf, st, size=14.5, bold=True, color=sc, first=True)
        set_p(tf, sb, size=11.5, color=C_TEXT, space_before=6)

    card(s_sys, Inches(0.85), Inches(4.15), Inches(5.75), Inches(2.45))
    tf_l = textbox(s_sys, Inches(1.05), Inches(4.27), Inches(5.35), Inches(2.20))
    set_p(tf_l, "Core Processing Modules", size=16, bold=True, color=C_BLUE, first=True)
    for h, b in [
        ("Pose Module (pose_estimation/):", "Extracts landmarks and maps them into our standard 16-joint body format."),
        ("Posture Rules (posture_analysis/):", "Checks joint visibility, calculates knee/hip/elbow angles, and detects form mistakes."),
        ("Rep Counter (exercises/):", "Tracks movement stages (Standing → Descending → Bottom → Ascending) to count reps."),
    ]:
        bold_body(tf_l, f"• {h}", b, hsize=12, bsize=11.5, sp=5)

    card(s_sys, Inches(6.85), Inches(4.15), Inches(5.65), Inches(2.45))
    tf_r = textbox(s_sys, Inches(7.05), Inches(4.27), Inches(5.25), Inches(2.20))
    set_p(tf_r, "Web Interface & Voice Feedback", size=16, bold=True, color=C_GREEN, first=True)
    for h, b in [
        ("Django Backend (main_app/):", "Serves exercise catalog pages, workout sessions, and live frame analysis APIs."),
        ("Live Skeleton Overlay:", "Draws clean bone lines and displays active phase, valid reps, and status banners."),
        ("Voice Coach (workout.js):", "Uses browser text-to-speech so users hear tips without staring at the screen."),
    ]:
        bold_body(tf_r, f"• {h}", b, hsize=12, bsize=11.5, sp=5)

    # 6. Datasets Survey & 115k Unified Dataset (Merged cleanly)
    s_ds = new_slide("6. Datasets: MPII, COCO & Unified 115k Dataset")
    dcomp_table = [
        ["Property", "MPII Human Pose", "MS-COCO Keypoints", "Unified Dataset (Ours)"],
        ["Usable Person Crops", "19,919 crops", "95,081 crops (>=9 joints)", "115,000 total crops"],
        ["Joint Layout", "16 body joints (with spine)", "17 joints (has eyes/ears)", "16 standard body joints"],
        ["Pelvis, Chest & Neck", "Labeled in all samples", "Not labeled in COCO", "Kept via training mask"],
        ["Visual Diversity", "Sports & gym activities", "Wide lighting, angles, poses", "Best of both datasets"],
        ["Train / Val / Test Split", "Standard split", "2017 train/val split", "80% / 10% / 10% (No leakage)"],
    ]
    tbl_sh = s_ds.shapes.add_table(len(dcomp_table), 4, Inches(0.85), Inches(1.55), Inches(11.65), Inches(2.75))
    tbl = tbl_sh.table
    tbl.columns[0].width = Inches(2.35)
    tbl.columns[1].width = Inches(2.90)
    tbl.columns[2].width = Inches(3.10)
    tbl.columns[3].width = Inches(3.30)
    for ri, row in enumerate(dcomp_table):
        is_hdr = ri == 0
        for ci, val in enumerate(row):
            fill = C_DARK if is_hdr else (C_BEST_BG if ci == 3 else (C_WHITE if ri % 2 == 1 else C_ROW_ALT))
            col = C_WHITE if is_hdr else (C_GREEN if ci == 3 else C_TEXT)
            style_cell(tbl.cell(ri, ci), val, size=11, bold=is_hdr or (ci == 3), color=col, fill=fill,
                       align=PP_ALIGN.CENTER if ci > 0 else PP_ALIGN.LEFT)

    # Bottom: Split badges + Zero leakage card
    badges = [
        ("TRAIN (80%)", "92,000 crops", C_GREEN),
        ("VALIDATION (10%)", "11,500 crops", C_ORANGE),
        ("HELD-OUT TEST (10%)", "11,500 crops", C_UPES_RED),
    ]
    for i, (lbl, val, col) in enumerate(badges):
        bx = Inches(0.85 + i * 3.92)
        card(s_ds, bx, Inches(4.50), Inches(3.75), Inches(0.90))
        tf = textbox(s_ds, bx + Inches(0.15), Inches(4.55), Inches(3.45), Inches(0.80))
        set_p(tf, f"{lbl}:  {val}", size=13.5, bold=True, color=col, first=True, align=PP_ALIGN.CENTER)

    card(s_ds, Inches(0.85), Inches(5.55), Inches(11.65), Inches(1.10), fill=C_ROW_ALT, border=C_BLUE)
    tf_lk = textbox(s_ds, Inches(1.05), Inches(5.63), Inches(11.25), Inches(0.95))
    set_p(tf_lk, "Zero Photo-Leakage Splitting Guarantee:", size=13, bold=True, color=C_BLUE, first=True)
    set_p(tf_lk, "Group photos contain multiple people. If Person A goes into Training and Person B from the same photo goes into Testing, the model memorizes room backgrounds. "
          "We grouped all crops by their original photo ID before splitting (seed=42), verifying 0 shared photos across Train, Validation, and Test sets.",
          size=11.5, color=C_TEXT, space_before=3)

    # 7. Standard 16-Joint Skeleton & Training Mask
    s_top = new_slide("7. Standard 16-Joint Skeleton & Training Mask")
    tbl_sh = s_top.shapes.add_table(17, 4, Inches(0.85), Inches(1.55), Inches(6.25), Inches(5.05))
    tbl = tbl_sh.table
    tbl.columns[0].width = Inches(0.65)
    tbl.columns[1].width = Inches(1.85)
    tbl.columns[2].width = Inches(1.85)
    tbl.columns[3].width = Inches(1.90)
    for ci, ht in enumerate(["ID", "Joint Name", "COCO Mapping", "Labeled %"]):
        style_cell(tbl.cell(0, ci), ht, size=11, bold=True, color=C_WHITE, fill=C_DARK, align=PP_ALIGN.CENTER)

    joints = [
        ("0", "Right Ankle", "COCO #16", "71.8%"),
        ("1", "Right Knee", "COCO #14", "82.0%"),
        ("2", "Right Hip", "COCO #12", "95.8%"),
        ("3", "Left Hip", "COCO #11", "95.8%"),
        ("4", "Left Knee", "COCO #13", "81.9%"),
        ("5", "Left Ankle", "COCO #15", "71.7%"),
        ("6", "Pelvis", "MPII Only", "17.3%"),
        ("7", "Thorax (Chest)", "MPII Only", "17.3%"),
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
        row_fill = C_WHITE if ri % 2 == 0 else C_ROW_ALT
        is_mpii = "MPII" in src
        style_cell(tbl.cell(ri + 1, 0), idx, size=10.5, bold=True, color=C_BLUE, fill=row_fill, align=PP_ALIGN.CENTER)
        style_cell(tbl.cell(ri + 1, 1), jname, size=10.5, bold=is_mpii, color=C_ORANGE if is_mpii else C_TEXT, fill=row_fill)
        style_cell(tbl.cell(ri + 1, 2), src, size=10.5, bold=is_mpii, color=C_ORANGE if is_mpii else C_MUTED, fill=row_fill, align=PP_ALIGN.CENTER)
        style_cell(tbl.cell(ri + 1, 3), vis, size=10.5, bold=False, color=C_TEXT, fill=row_fill, align=PP_ALIGN.CENTER)

    card(s_top, Inches(7.35), Inches(1.55), Inches(5.15), Inches(5.05))
    tf = textbox(s_top, Inches(7.55), Inches(1.70), Inches(4.75), Inches(4.75))
    set_p(tf, "How the Training Mask Works", size=16.5, bold=True, color=C_ORANGE, first=True)
    set_p(tf, "The Problem with Mixing Datasets", size=13.5, bold=True, color=C_BLUE, space_before=10)
    set_p(tf, "COCO images do not have labels for Pelvis, Thorax, Neck, or Head Top (highlighted in orange). Without a mask, training would treat those missing joints as zero and confuse the model on 82.7% of the dataset.",
          size=12, color=C_TEXT, space_before=4)
    set_p(tf, "Our Simple Fix: Binary Mask (0 or 1)", size=13.5, bold=True, color=C_BLUE, space_before=10)
    set_p(tf, "Every image carries a 16-value checklist:\n"
          "• Mask = 1: Joint has a valid label → include in training loss.\n"
          "• Mask = 0: Label missing → ignore completely during error calculation.",
          size=12, color=C_TEXT, space_before=4)
    set_p(tf, "Joint Visibility Flags", size=13.5, bold=True, color=C_BLUE, space_before=10)
    set_p(tf, "0 = Not labeled   |   1 = Hidden behind body   |   2 = Clearly visible",
          size=12, color=C_MUTED, space_before=4)

    # 8. Image Preprocessing, Augmentation & Heatmaps (Merged & Jargon-Free)
    s_prep = new_slide("8. Image Preprocessing, Augmentation & Target Heatmaps")
    prep_cards = [
        ("1. Person Crop + Letterbox Padding",
         "• Added a 20% border margin around each person so raised hands and feet never get clipped.\n"
         "• Used black border padding (letterboxing) to resize images to 256×256 without stretching body widths or distorting knee angles.",
         C_BLUE),
        ("2. On-the-Fly Data Augmentation",
         "• Horizontal Flip (50% chance): Mirrors the photo and swaps Left↔Right joint IDs.\n"
         "• Lighting Changes: Slight random brightness (±15%) and contrast (0.85–1.15×) so the model works in dim or bright rooms.",
         C_ORANGE),
        ("3. Target Heatmaps (64×64 Probability Maps)",
         "• Instead of guessing exact raw (x, y) pixel numbers, the model outputs 16 smooth heatmaps (one per joint).\n"
         "• Each true joint is drawn as a soft Gaussian spot (σ = 2.0 px); the brightest pixel during testing gives the joint's location.",
         C_GREEN),
        ("4. Masked Mean Squared Error Loss",
         "• Loss = Σ [ Weight_j × Mask_j × (Predicted − True)² ] / Active_Joints\n"
         "• Only labeled joints (Mask = 1) affect training. Later versions also gave extra weight to wrists (1.5×) and ankles (1.2×).",
         C_UPES_RED),
    ]
    for i, (title, desc, col) in enumerate(prep_cards):
        row, ci = i // 2, i % 2
        card(s_prep, Inches(0.85 + ci * 5.85), Inches(1.55 + row * 2.50), Inches(5.65), Inches(2.35))
        tf = textbox(s_prep, Inches(1.05 + ci * 5.85), Inches(1.67 + row * 2.50), Inches(5.25), Inches(2.12))
        set_p(tf, title, size=15.5, bold=True, color=col, first=True)
        set_p(tf, desc, size=12, color=C_TEXT, space_before=6)

    # 9. Custom Model Evolution: Phases V1 to V5
    s_v15 = new_slide("9. Custom Model Training Evolution: Phases V1 to V5")
    phases_info = [
        ("V1: 4-Layer Scratch CNN (12.67%)",
         "Trained from random weights on 3.6k MPII images (95K params). Too shallow to understand full-body context; ankles & wrists scored <5%.",
         C_MUTED),
        ("V2: Frozen MobileNetV2 (19.80%)",
         "Used pretrained MobileNetV2 (~3.9M params) with backbone frozen on 19.9k MPII images. Features stayed too generic for precise joints.",
         C_ORANGE),
        ("V3: Fine-Tuned MobileNetV2 (62.40%)",
         "Unfroze MobileNetV2 at a careful 1e-5 learning rate with gradient clipping. Accuracy jumped 3× once the encoder adapted to human poses.",
         C_BLUE),
        ("V4: PyTorch FPN Mixed Precision (68.50%)",
         "Switched to PyTorch FP16 (~4.5M params) with Cosine LR schedule and different learning rates for backbone vs decoder on RTX 2050.",
         C_BLUE),
        ("V5: ResNet-50 Weighted Loss (73.80%)",
         "Upgraded backbone to ResNet-50 (~26M params) in TensorFlow and boosted loss weights on wrists (1.5×) & ankles (1.2×) to fix limb errors.",
         C_GREEN),
    ]
    for i, (head, desc, col) in enumerate(phases_info):
        top = Inches(1.52 + i * 1.03)
        card(s_v15, Inches(0.85), top, Inches(11.65), Inches(0.93), border=col if i == 4 else C_BORDER)
        tf = textbox(s_v15, Inches(1.05), top + Inches(0.08), Inches(11.25), Inches(0.78))
        set_p(tf, head, size=14, bold=True, color=col, first=True)
        set_p(tf, desc, size=11.5, color=C_TEXT, space_before=2)

    # 10. Final Deep Model: PoseVision-16 Architecture
    s_pv = new_slide("10. Final Deep Model: PoseVision-16 Architecture")
    card(s_pv, Inches(0.85), Inches(1.55), Inches(6.00), Inches(5.05))
    tf_l = textbox(s_pv, Inches(1.05), Inches(1.70), Inches(5.60), Inches(4.75))
    set_p(tf_l, "ResNet-50 Backbone + Deconvolution Head", size=16.5, bold=True, color=C_BLUE, first=True)
    set_p(tf_l, "1. Backbone Encoder: ResNet-50 (ImageNet Pretrained)", size=13.5, bold=True, color=C_GREEN, space_before=8)
    set_p(tf_l, "Takes a 256×256×3 person crop through 50 residual layers down to an 8×8×2048 feature grid. Residual skip links keep gradients healthy in deep layers.",
          size=12, color=C_TEXT, space_before=3)
    set_p(tf_l, "2. Upsampling Decoder: 3× Transposed Convolutions", size=13.5, bold=True, color=C_ORANGE, space_before=8)
    set_p(tf_l, "• DeConv1: 8×8 → 16×16 (256 filters, 4×4 kernel, stride 2)\n"
          "• DeConv2: 16×16 → 32×32 (256 filters, 4×4 kernel, stride 2)\n"
          "• DeConv3: 32×32 → 64×64 (256 filters, 4×4 kernel, stride 2)\n"
          "Each layer uses BatchNorm + ReLU so the network learns the best way to rebuild joint detail.",
          size=12, color=C_TEXT, space_before=3)
    set_p(tf_l, "3. Output Head: Dropout (0.1) + 1×1 Conv2D", size=13.5, bold=True, color=C_UPES_RED, space_before=8)
    set_p(tf_l, "Outputs 16 spatial heatmaps (64×64×16) in Float32 for accurate peak localization.", size=12, color=C_TEXT, space_before=3)

    card(s_pv, Inches(7.10), Inches(1.55), Inches(5.40), Inches(5.05))
    tf_r = textbox(s_pv, Inches(7.30), Inches(1.70), Inches(5.00), Inches(4.75))
    set_p(tf_r, "Two-Stage Training Strategy", size=16.5, bold=True, color=C_ORANGE, first=True)
    for h, b in [
        ("Stage 1 — Warmup (4 Epochs):", "Backbone weights are frozen while only the new deconvolution head trains at LR = 1e-3. Prevents random decoder gradients from damaging pretrained ResNet features."),
        ("Stage 2 — Full Fine-Tuning (up to 100 Epochs):", "Entire 26.1M-parameter model unlocks and trains end-to-end at LR = 1e-4 using AdamW (weight decay 1e-4)."),
        ("Smart Schedules:", "ReduceLROnPlateau halves LR after 3 flat epochs; EarlyStopping halts after 8 non-improving epochs and restores best weights."),
        ("Dual-GPU Training:", "Trained across 2× NVIDIA T4 GPUs with FP16 mixed precision (global batch size = 64)."),
    ]:
        bold_body(tf_r, f"• {h}", b, hsize=12.5, bsize=11.5, sp=6)

    # 11. PoseVision-16: Layers, Parameters & Settings
    s_params = new_slide("11. PoseVision-16: Layers, Parameters & Settings")
    param_tbl_data = [
        ["Layer / Block", "Output Shape", "Parameters", "Precision", "Purpose"],
        ["Input Layer", "(256, 256, 3)", "0", "Float32", "Normalized letterboxed person image"],
        ["ResNet-50 Stage 1–2", "(64, 64, 256)", "215,808", "Float16", "Basic edges, clothing & body outlines"],
        ["ResNet-50 Stage 3", "(32, 32, 512)", "1,219,584", "Float16", "Limb segments & joint textures"],
        ["ResNet-50 Stage 4", "(16, 16, 1024)", "7,098,368", "Float16", "Mid-body posture & part relationships"],
        ["ResNet-50 Stage 5", "(8, 8, 2048)", "14,964,736", "Float16", "Full-body spatial context"],
        ["DeConv Block 1 + BN", "(16, 16, 256)", "2,097,664", "Float16", "Upsamples 8×8 → 16×16"],
        ["DeConv Block 2 + BN", "(32, 32, 256)", "262,656", "Float16", "Upsamples 16×16 → 32×32"],
        ["DeConv Block 3 + BN", "(64, 64, 256)", "262,656", "Float16", "Upsamples 32×32 → 64×64"],
        ["Dropout (0.1)", "(64, 64, 256)", "0", "Float16", "Prevents overfitting on training images"],
        ["Final 1×1 Conv Head", "(64, 64, 16)", "4,112", "Float32", "Generates 16 joint heatmaps"],
        ["TOTAL PARAMETERS", "--", "26,125,584", "--", "Trainable: 26,072,464 | Non-trainable: 53,120"],
    ]
    pt_sh = s_params.shapes.add_table(len(param_tbl_data), 5, Inches(0.85), Inches(1.55), Inches(11.65), Inches(5.00))
    pt = pt_sh.table
    pt.columns[0].width = Inches(2.45)
    pt.columns[1].width = Inches(1.55)
    pt.columns[2].width = Inches(1.45)
    pt.columns[3].width = Inches(1.15)
    pt.columns[4].width = Inches(5.05)
    for ri, row in enumerate(param_tbl_data):
        is_hdr = ri == 0
        is_tot = ri == len(param_tbl_data) - 1
        for ci, val in enumerate(row):
            fill = C_DARK if is_hdr else (C_BEST_BG if is_tot else (C_WHITE if ri % 2 == 1 else C_ROW_ALT))
            col = C_WHITE if is_hdr else (C_GREEN if is_tot else C_TEXT)
            style_cell(pt.cell(ri, ci), val, size=10.5, bold=is_hdr or is_tot, color=col, fill=fill,
                       align=PP_ALIGN.CENTER if (1 <= ci <= 3) else PP_ALIGN.LEFT)

    # 12. Accuracy Metric (PCK) & Model Benchmark Matrix
    s_bench = new_slide("12. How We Measure Accuracy (PCK) & Model Comparison")
    card(s_bench, Inches(0.85), Inches(1.55), Inches(11.65), Inches(1.30), fill=C_ROW_ALT, border=C_BLUE)
    tf_ev = textbox(s_bench, Inches(1.05), Inches(1.62), Inches(11.25), Inches(1.15))
    set_p(tf_ev, "Evaluation Metric: PCK (Percentage of Correct Keypoints)", size=14.5, bold=True, color=C_BLUE, first=True)
    set_p(tf_ev, "A predicted joint is counted as \"correct\" if it lands within a small radius of the ground-truth joint:\n"
          "• PCK@0.2: Within 20% of the person's torso length (~3.2 px on 64×64 grid) — fair across tall & short people.\n"
          "• PCK@3px: Strict fixed 3-pixel radius on the 64×64 heatmap (~12 px on 256×256 image).",
          size=11.5, color=C_TEXT, space_before=3)

    headers = ["Model Version", "Architecture", "Params", "Dataset", "Val Loss", "PCK@3px", "PCK@0.2"]
    bench_data = [
        ["V1 Scratch CNN", "4-Layer CNN (No Pretrain)", "~95K", "MPII (3.6k)", "0.002869", "23.40%", "12.67%"],
        ["V2 Frozen MobileNetV2", "Frozen MobileNetV2 + FPN", "~3.9M", "MPII (19.9k)", "0.002353", "38.79%", "19.80%"],
        ["V3 Fine-Tuned MobileNetV2", "Unfrozen MobileNetV2", "~3.9M", "MPII (3.6k)", "0.002207", "78.20%", "62.40%"],
        ["V4 MobileNetV2 PyTorch", "MobileNetV2 FPN (FP16)", "~4.5M", "MPII (19.9k)", "0.001183", "81.45%", "68.50%"],
        ["V5 ResNet-50 TF", "ResNet-50 + Weighted Loss", "~26.0M", "MPII (19.9k)", "0.001062", "85.44%", "73.80%"],
        ["PoseVision-16 (Final) ★", "ResNet-50 + Deconv Head", "26.1M", "Unified (115k)", "0.000620", ">94.50%", ">88.60%"],
    ]
    tb_sh = s_bench.shapes.add_table(len(bench_data) + 1, len(headers), Inches(0.85), Inches(3.00), Inches(11.65), Inches(3.05))
    tb_t = tb_sh.table
    tb_t.columns[0].width = Inches(2.30)
    tb_t.columns[1].width = Inches(2.50)
    tb_t.columns[2].width = Inches(1.00)
    tb_t.columns[3].width = Inches(1.65)
    tb_t.columns[4].width = Inches(1.30)
    tb_t.columns[5].width = Inches(1.45)
    tb_t.columns[6].width = Inches(1.45)
    for ci, ht in enumerate(headers):
        style_cell(tb_t.cell(0, ci), ht, size=11, bold=True, color=C_WHITE, fill=C_DARK, align=PP_ALIGN.CENTER)
    for ri, rvals in enumerate(bench_data):
        is_best = ri == len(bench_data) - 1
        for ci, val in enumerate(rvals):
            fill = C_BEST_BG if is_best else (C_WHITE if ri % 2 == 0 else C_ROW_ALT)
            col = C_GREEN if is_best else C_TEXT
            style_cell(tb_t.cell(ri + 1, ci), val, size=10.5, bold=is_best, color=col, fill=fill,
                       align=PP_ALIGN.LEFT if ci <= 1 else PP_ALIGN.CENTER)

    card(s_bench, Inches(0.85), Inches(6.18), Inches(11.65), Inches(0.52), fill=C_ROW_ALT)
    tf_b = textbox(s_bench, Inches(1.05), Inches(6.23), Inches(11.25), Inches(0.42))
    set_p(tf_b, "Clear Step-by-Step Gain: 12.67% → 19.80% → 62.40% → 68.50% → 73.80% → >88.60% PCK@0.2 (>91.20% PCK@0.5).",
          size=12, bold=True, color=C_BLUE, first=True)

    # 13. Per-Joint Accuracy Breakdown
    s_pj = new_slide("13. Per-Joint Accuracy: Solving Extremity Errors")
    pj_headers = ["Body Joint Group", "V1 (Scratch)", "V2 (Frozen)", "V3 (Fine-Tuned)", "V5 (Weighted)", "PoseVision-16"]
    pj_rows = [
        ["Pelvis (Center)", "18.4%", "54.09%", "82.4%", "89.2%", "96.4%"],
        ["Thorax (Chest)", "21.2%", "71.58%", "88.1%", "92.4%", "97.8%"],
        ["Head Top", "25.7%", "58.20%", "85.6%", "91.0%", "95.9%"],
        ["Shoulders (L/R Avg)", "16.8%", "52.98%", "84.3%", "88.7%", "94.8%"],
        ["Elbows (L/R Avg)", "9.4%", "31.27%", "71.8%", "81.2%", "91.3%"],
        ["Hips (L/R Avg)", "14.2%", "35.03%", "79.5%", "86.1%", "93.7%"],
        ["Knees (L/R Avg)", "6.8%", "30.40%", "70.2%", "82.8%", "91.5%"],
        ["Ankles (Fast Extremity)", "3.9%", "40.88%", "68.4%", "82.1%", "89.4%"],
        ["Wrists (Fastest Extremity)", "2.8%", "26.17%", "64.1%", "79.6%", "87.8%"],
    ]
    pjt_sh = s_pj.shapes.add_table(len(pj_rows) + 1, len(pj_headers), Inches(0.85), Inches(1.55), Inches(11.65), Inches(4.15))
    pjt = pjt_sh.table
    pjt.columns[0].width = Inches(2.65)
    for ci in range(1, 6):
        pjt.columns[ci].width = Inches(1.80)
    for ci, ht in enumerate(pj_headers):
        style_cell(pjt.cell(0, ci), ht, size=11, bold=True, color=C_WHITE, fill=C_DARK, align=PP_ALIGN.CENTER)
    for ri, rvals in enumerate(pj_rows):
        is_hard = "Wrists" in rvals[0] or "Ankles" in rvals[0]
        for ci, val in enumerate(rvals):
            fill = RGBColor(254, 242, 242) if (is_hard and ci <= 2) else (C_BEST_BG if ci == 5 else (C_WHITE if ri % 2 == 0 else C_ROW_ALT))
            col = C_GREEN if ci == 5 else (C_UPES_RED if (is_hard and ci <= 2) else C_TEXT)
            style_cell(pjt.cell(ri + 1, ci), val, size=10.5, bold=(ci == 5), color=col, fill=fill,
                       align=PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER)

    card(s_pj, Inches(0.85), Inches(5.88), Inches(11.65), Inches(0.82), fill=C_ROW_ALT)
    tf_pj = textbox(s_pj, Inches(1.05), Inches(5.94), Inches(11.25), Inches(0.70))
    set_p(tf_pj, "Why This Matters:", size=12.5, bold=True, color=C_BLUE, first=True)
    set_p(tf_pj, "Torso points barely move and are easy to spot, whereas fast-moving wrists and ankles failed in V1–V2 (<30%). Weighted limb loss (V5) plus deconvolution upsampling on 115k samples (PoseVision-16) lifted wrist accuracy to 87.8% and ankles to 89.4%.",
          size=11.5, color=C_TEXT, space_before=2)

    # 14. Phase Progression Visuals (V1–V5)
    s_pviz = new_slide("14. Visual Progression Across Training Phases (V1–V5)")
    for i, (title, img_path) in enumerate(VIZ_PHASES):
        row, col = i // 2, i % 2
        left = Inches(0.85 + col * 5.85)
        top = Inches(1.50 + row * 2.60)
        card(s_pviz, left, top, Inches(5.65), Inches(2.48))
        tf = textbox(s_pviz, left + Inches(0.15), top + Inches(0.06), Inches(5.35), Inches(0.32))
        set_p(tf, title, size=12.5, bold=True, color=C_BLUE, first=True)
        add_picture_fit(s_pviz, img_path, left + Inches(0.15), top + Inches(0.38), Inches(5.35), Inches(2.04))

    # 15. PoseVision-16 Held-Out Test Set Visual Results
    s_r16 = new_slide("15. PoseVision-16: Held-Out Test Set Predictions")
    for i, img_path in enumerate(VIZ_PV16):
        row, col = i // 2, i % 2
        left = Inches(0.85 + col * 5.85)
        top = Inches(1.50 + row * 2.40)
        card(s_r16, left, top, Inches(5.65), Inches(2.30))
        add_picture_fit(s_r16, img_path, left + Inches(0.12), top + Inches(0.08), Inches(5.41), Inches(2.14))

    card(s_r16, Inches(0.85), Inches(6.32), Inches(11.65), Inches(0.42), fill=C_ROW_ALT)
    tf = textbox(s_r16, Inches(1.05), Inches(6.35), Inches(11.25), Inches(0.36))
    set_p(tf, "Evaluated on unseen MPII (14–16 joints) & COCO (12 visible joints) test images from our zero-leakage 10% test split.",
          size=11.5, color=C_MUTED, first=True, align=PP_ALIGN.CENTER)

    # 16. Biomechanics: Keypoint Selection & Joint Angles (Restyled into UPES Theme — NO duplicate image!)
    s_bio1 = new_slide("16. Biomechanics: Keypoint Selection & Joint Angles")
    card(s_bio1, Inches(0.85), Inches(1.55), Inches(5.80), Inches(5.05), fill=C_WHITE)
    add_picture_fit(s_bio1, BIO_DIAGRAMS["skeleton"], Inches(0.95), Inches(1.65), Inches(5.60), Inches(4.85))

    card(s_bio1, Inches(6.85), Inches(1.55), Inches(5.65), Inches(5.05))
    tf_bio1 = textbox(s_bio1, Inches(7.05), Inches(1.70), Inches(5.25), Inches(4.75))
    set_p(tf_bio1, "Selected Landmarks & Angle Formulas", size=16.5, bold=True, color=C_BLUE, first=True)
    for h, b in [
        ("Key Squat Joints Used:", "Shoulders, Hips, Knees, and Ankles (plus Heel & Foot Index when checking foot alignment in side view)."),
        ("Reliability Filtering:", "Before calculating angles, each joint must pass confidence >= 0.50, stay inside frame bounds, and have no sudden single-frame spike."),
        ("3-Point Joint Angle:", "θ = arccos( clamp( (A−B)·(C−B) / (||A−B||·||C−B||), -1, 1 ) ) × 180/π\nUsed for Knee angle (Hip–Knee–Ankle), Hip angle, and Elbow angle."),
        ("Aspect-Ratio Scaling:", "Horizontal distances use x' = x · (Width / Height) so widescreen cameras don't distort distance checks."),
        ("Scope Note:", "Measurements act as practical 2D camera posture guides rather than medical 3D lab equipment."),
    ]:
        bold_body(tf_bio1, f"• {h}", b, hsize=12, bsize=11.5, sp=6)

    # 17. Squat Posture Rules & Kinematic Thresholds (Restyled into UPES Theme)
    s_bio2 = new_slide("17. Squat Form Rules & View-Specific Thresholds")
    card(s_bio2, Inches(0.85), Inches(1.50), Inches(11.65), Inches(2.55), fill=C_WHITE)
    add_picture_fit(s_bio2, BIO_DIAGRAMS["squat_phases"], Inches(0.95), Inches(1.58), Inches(11.45), Inches(2.38))

    rule_tbl = [
        ["Rule / Metric", "How It Is Measured", "Camera View", "Active Threshold"],
        ["Knee Flexion / Depth", "Angle at Hip → Knee → Ankle", "Side / Front", "Deep <= 100°  |  Half <= 120°"],
        ["Hip Angle", "Angle at Shoulder → Hip → Knee", "Side View", "Bottom range: 60° to 120°"],
        ["Thigh Position", "Vertical gap |y_hip − y_knee|", "Side View", "At bottom: Δy <= 0.20"],
        ["Knee-to-Foot Align.", "Horizontal gap |x'_knee − x'_foot|", "Side (Optional)", "At bottom: Δx <= 0.10"],
        ["Knee Valgus & Balance", "Knee/Ankle ratio & |θ_L − θ_R|", "Front View", "Ratio >= 0.65 (θ<140°) | Diff <= 25°"],
        ["Stance Width", "Ankle width / Shoulder width", "Front View", "Standard [0.75, 1.25] | Wide [1.30, 1.50]"],
    ]
    rt_sh = s_bio2.shapes.add_table(len(rule_tbl), 4, Inches(0.85), Inches(4.18), Inches(11.65), Inches(2.52))
    rt = rt_sh.table
    rt.columns[0].width = Inches(2.35)
    rt.columns[1].width = Inches(3.25)
    rt.columns[2].width = Inches(1.85)
    rt.columns[3].width = Inches(4.20)
    for ri, row in enumerate(rule_tbl):
        is_hdr = ri == 0
        for ci, val in enumerate(row):
            fill = C_DARK if is_hdr else (C_WHITE if ri % 2 == 1 else C_ROW_ALT)
            col = C_WHITE if is_hdr else C_TEXT
            style_cell(rt.cell(ri, ci), val, size=10.5, bold=is_hdr or ci == 0, color=col, fill=fill,
                       align=PP_ALIGN.CENTER if ci == 2 else PP_ALIGN.LEFT)

    # 18. Posture Error Detection & Corrective Cues (Restyled into UPES Theme)
    s_bio3 = new_slide("18. Posture Error Detection & Corrective Cues")
    card(s_bio3, Inches(0.85), Inches(1.50), Inches(11.65), Inches(3.55), fill=C_WHITE)
    add_picture_fit(s_bio3, BIO_DIAGRAMS["error_cases"], Inches(0.95), Inches(1.58), Inches(11.45), Inches(3.40))

    err_cards = [
        ("1. Knee Valgus (ERROR)", "Front: d_knee < 0.65 × d_ankle\n\"Knees caving inward. Push knees outward over toes.\"", C_UPES_RED),
        ("2. Shallow Depth (WARN)", "Reversed up before target depth\n\"Try reaching the selected squat depth.\"", C_ORANGE),
        ("3. Thigh / Hip Offset (WARN)", "Δy > 0.20 or hip angle outside [60°,120°]\n\"Check thigh / Adjust hip position.\"", C_BLUE),
        ("4. Knee-Foot & Asymmetry", "Side Δx > 0.10 | Front |θ_L−θ_R| > 25°\n\"Check alignment / Uneven weight.\"", C_GREEN),
    ]
    for i, (et, eb, ec) in enumerate(err_cards):
        bx = Inches(0.85 + i * 2.95)
        card(s_bio3, bx, Inches(5.18), Inches(2.80), Inches(1.52), border=ec)
        tf = textbox(s_bio3, bx + Inches(0.10), Inches(5.24), Inches(2.60), Inches(1.40))
        set_p(tf, et, size=11.5, bold=True, color=ec, first=True)
        set_p(tf, eb, size=10.5, color=C_TEXT, space_before=4)

    # 19. Repetition Counter & Movement Phases (Restyled into UPES Theme)
    s_bio4 = new_slide("19. Repetition Counter & Movement Phase Logic")
    card(s_bio4, Inches(0.85), Inches(1.55), Inches(7.25), Inches(5.05), fill=C_WHITE)
    tf_fsm_hdr = textbox(s_bio4, Inches(1.05), Inches(1.65), Inches(6.85), Inches(0.75))
    set_p(tf_fsm_hdr, "5-Stage Squat Cycle:  Standing (>=155°) → Descending (<145°) → Bottom (<=100°/120°) → Ascending (+15°) → Standing (+1 Rep)",
          size=12, bold=True, color=C_BLUE, first=True)
    add_picture_fit(s_bio4, BIO_DIAGRAMS["fsm_curve"], Inches(0.95), Inches(2.40), Inches(7.05), Inches(4.05))

    card(s_bio4, Inches(8.30), Inches(1.55), Inches(4.20), Inches(5.05))
    tf_sg = textbox(s_bio4, Inches(8.48), Inches(1.70), Inches(3.84), Inches(4.75))
    set_p(tf_sg, "Built-In Counting Safeguards", size=15.5, bold=True, color=C_GREEN, first=True)
    for h, b in [
        ("1. Smooth Angle History:", "Averages the last 4 frames so tiny landmark jitters do not trigger false phase changes."),
        ("2. Bottom Hold Check:", "Requires >= 2 consecutive frames at target depth plus a 15° rise margin before ascending."),
        ("3. Half-Rep Rejection:", "Standing back up early (>12° reversal above 115°) logs an incomplete rep instead of counting +1."),
        ("4. Brief Drop Tolerance:", "Handles short tracking flickers and resets safely if person leaves frame for >25 frames."),
        ("5. Fair Rep Counting:", "Counts completed movement cycles independently so posture warnings still give feedback."),
    ]:
        bold_body(tf_sg, h, b, hsize=11.5, bsize=11, sp=5)

    # 20. Web Application, Frontend & Voice Coaching (Merged & Restyled into UPES Theme)
    s_web = new_slide("20. Web Application, Frontend & Voice Coaching")
    card(s_web, Inches(0.85), Inches(1.55), Inches(5.75), Inches(5.05))
    tf_wl = textbox(s_web, Inches(1.05), Inches(1.70), Inches(5.35), Inches(4.75))
    set_p(tf_wl, "Django & Frontend Workout Interface", size=16.5, bold=True, color=C_BLUE, first=True)
    for h, b in [
        ("Tech Stack:", "Built with Django templates, HTML5, CSS3, and JavaScript (static/js/workout.js) connected to Python posture analyzers."),
        ("Main User Screens:", "Home page, Exercise Catalog (Bodyweight Squat & Bicep Curl), Live Workout HUD, and Session Summary."),
        ("Live Controls:", "Supports live camera feed, Camera View switcher (Side/Front), Target Depth (Deep/Half), and Debug Mode."),
        ("Status & Rep Panel:", "Shows active phase pill, large valid-repetition counter, color-coded Form feedback box, and live joint angles."),
    ]:
        bold_body(tf_wl, f"• {h}", b, hsize=12.5, bsize=11.5, sp=6)

    card(s_web, Inches(6.85), Inches(1.55), Inches(5.65), Inches(5.05))
    tf_wr = textbox(s_web, Inches(7.05), Inches(1.70), Inches(5.25), Inches(4.75))
    set_p(tf_wr, "Real-Time Voice Annotations (Web Speech API)", size=16.5, bold=True, color=C_GREEN, first=True)
    for h, b in [
        ("Why Voice Matters:", "Users mid-squat cannot keep reading screen text; spoken audio delivers instant hands-free correction."),
        ("How It Works:", "Uses SpeechSynthesisUtterance and speechSynthesis.speak() inside updateStatusBanner() whenever feedback changes."),
        ("Smart Audio Rules:", "Calls speechSynthesis.cancel() on older queued phrases so repeated alerts never pile up or lag behind movement."),
        ("Sample Spoken Prompts:", "\"Ready. Engage your lats and begin your next rep.\" | \"Adjust your hip position.\" | \"Try reaching the selected squat depth.\""),
    ]:
        bold_body(tf_wr, f"• {h}", b, hsize=12.5, bsize=11.5, sp=6)

    # 21. LIVE OUTPUT RESULTS SLIDE 1: Real-Time Squat Tracking Sequence (Images 1-3)
    s_out1 = new_slide("21. Live Output Results: Real-Time Squat Tracking")

    # Top-Left: Standing Ready
    card(s_out1, Inches(0.85), Inches(1.50), Inches(5.70), Inches(2.55))
    tf1 = textbox(s_out1, Inches(1.00), Inches(1.54), Inches(5.40), Inches(0.28))
    set_p(tf1, "1. Standing / Ready — Full Skeleton Tracked (Form: Good)", size=11.5, bold=True, color=C_BLUE, first=True)
    add_picture_fit(s_out1, LIVE_APP_IMGS["standing_ready"], Inches(0.95), Inches(1.84), Inches(5.50), Inches(2.15))

    # Top-Right: Descending
    card(s_out1, Inches(6.78), Inches(1.50), Inches(5.70), Inches(2.55))
    tf2 = textbox(s_out1, Inches(6.93), Inches(1.54), Inches(5.40), Inches(0.28))
    set_p(tf2, "2. Descending Phase — \"Move straight down...\" Cue Active", size=11.5, bold=True, color=C_ORANGE, first=True)
    add_picture_fit(s_out1, LIVE_APP_IMGS["descending"], Inches(6.88), Inches(1.84), Inches(5.50), Inches(2.15))

    # Bottom-Left: Deep Bottom
    card(s_out1, Inches(0.85), Inches(4.18), Inches(5.70), Inches(2.55))
    tf3 = textbox(s_out1, Inches(1.00), Inches(4.22), Inches(5.40), Inches(0.28))
    set_p(tf3, "3. Deep Squat Bottom — Knees & Hips Tracked Under Flexion", size=11.5, bold=True, color=C_GREEN, first=True)
    add_picture_fit(s_out1, LIVE_APP_IMGS["deep_bottom"], Inches(0.95), Inches(4.52), Inches(5.50), Inches(2.15))

    # Bottom-Right: Live Output Summary Card
    card(s_out1, Inches(6.78), Inches(4.18), Inches(5.70), Inches(2.55), fill=C_ROW_ALT, border=C_BLUE)
    tf4 = textbox(s_out1, Inches(6.98), Inches(4.28), Inches(5.30), Inches(2.35))
    set_p(tf4, "What These Live Captures Prove", size=15, bold=True, color=C_BLUE, first=True)
    for h, b in [
        ("Challenging Room Lighting:", "Maintains clean 16-joint skeleton tracking even with strong window backlight behind the user."),
        ("Real-Time Phase Detection:", "Smoothly updates phase pills from STANDING → DESCENDING as knee angle crosses 145°."),
        ("Configurable Controls:", "Side View camera mode and Deep Squat depth target actively drive the live kinematics panel."),
    ]:
        bold_body(tf4, f"• {h}", b, hsize=11.5, bsize=11, sp=4)

    # 22. LIVE OUTPUT RESULTS SLIDE 2: Rep Counting, Feedback Alerts & Video Demo (Images 4-5)
    s_out2 = new_slide("22. Live Output Results: Rep Counting, Feedback & Video Demo")

    # Top-Left: Valid Rep = 1 + Hip Tracking Notice
    card(s_out2, Inches(0.85), Inches(1.50), Inches(5.70), Inches(3.05))
    tf_o4 = textbox(s_out2, Inches(1.00), Inches(1.55), Inches(5.40), Inches(0.32))
    set_p(tf_o4, "4. Valid Rep Counted (Reps: 1 | ASCENDING) + Hip Position Notice", size=11.5, bold=True, color=C_GREEN, first=True)
    add_picture_fit(s_out2, LIVE_APP_IMGS["rep_counted"], Inches(0.95), Inches(1.90), Inches(5.50), Inches(2.58))

    # Top-Right: Squat Depth Prompt
    card(s_out2, Inches(6.78), Inches(1.50), Inches(5.70), Inches(3.05))
    tf_o5 = textbox(s_out2, Inches(6.93), Inches(1.55), Inches(5.40), Inches(0.32))
    set_p(tf_o5, "5. Depth Guidance — \"Try reaching the selected squat depth.\"", size=11.5, bold=True, color=C_ORANGE, first=True)
    add_picture_fit(s_out2, LIVE_APP_IMGS["depth_prompt"], Inches(6.88), Inches(1.90), Inches(5.50), Inches(2.58))

    # Bottom: Prominent Video Demo Link Box + Output Modes
    card(s_out2, Inches(0.85), Inches(4.72), Inches(11.63), Inches(1.98), fill=RGBColor(239, 246, 255), border=C_BLUE)
    tf_v = textbox(s_out2, Inches(1.15), Inches(4.84), Inches(11.03), Inches(1.75))
    set_p(tf_v, "📹  Live System Demonstration & Video Walkthrough", size=18, bold=True, color=C_BLUE, first=True, align=PP_ALIGN.CENTER)
    set_p(tf_v, "[  Insert / Click Demo Video Link Here (Google Drive / YouTube / Local Demo MP4)  ]",
          size=14.5, bold=True, color=C_DARK, align=PP_ALIGN.CENTER, space_before=6)
    set_p(tf_v, "Supports 3 modes: Live Webcam Coaching  |  Recorded Workout Video Upload  |  Single Exercise Image Analysis",
          size=12, color=C_MUTED, align=PP_ALIGN.CENTER, space_before=8)

    # 23. System Speed (FPS), Key Experiments & Limitations (Merged cleanly to keep deck crisp)
    s_perf = new_slide("23. System Speed (FPS), Key Experiments & Limitations")
    hw_table = [
        ["Hardware Setup", "Precision Mode", "Time / Frame", "Speed (FPS)", "Real-Time Suitability"],
        ["NVIDIA RTX 2050 (Laptop)", "FP16 Mixed Precision", "12.4 ms", "80.6 FPS", "Ultra-Smooth (Real-Time)"],
        ["NVIDIA RTX 2050 (Laptop)", "FP32 Standard", "24.8 ms", "40.3 FPS", "Smooth (Real-Time)"],
        ["Intel Core i5 (Laptop CPU)", "OpenVINO INT8", "28.5 ms", "35.1 FPS", "Smooth CPU Fallback"],
        ["Dual NVIDIA T4 (Cloud)", "FP16 Distributed", "6.2 ms (batch=64)", "161.2 FPS", "Fast Batch Training/Eval"],
    ]
    hwt_sh = s_perf.shapes.add_table(len(hw_table), 5, Inches(0.85), Inches(1.52), Inches(11.65), Inches(2.15))
    hwt = hwt_sh.table
    hwt.columns[0].width = Inches(2.65)
    hwt.columns[1].width = Inches(2.25)
    hwt.columns[2].width = Inches(1.85)
    hwt.columns[3].width = Inches(1.65)
    hwt.columns[4].width = Inches(3.25)
    for ri, row in enumerate(hw_table):
        is_hdr = ri == 0
        for ci, val in enumerate(row):
            fill = C_DARK if is_hdr else (C_BEST_BG if "Ultra" in val else (C_WHITE if ri % 2 == 1 else C_ROW_ALT))
            col = C_WHITE if is_hdr else (C_GREEN if "Ultra" in val else C_TEXT)
            style_cell(hwt.cell(ri, ci), val, size=10.5, bold=is_hdr or "Ultra" in val, color=col, fill=fill,
                       align=PP_ALIGN.CENTER if 1 <= ci <= 3 else PP_ALIGN.LEFT)

    card(s_perf, Inches(0.85), Inches(3.85), Inches(5.75), Inches(2.80))
    tf_abl = textbox(s_perf, Inches(1.05), Inches(3.97), Inches(5.35), Inches(2.56))
    set_p(tf_abl, "Key Experiments: What Worked Best", size=15, bold=True, color=C_GREEN, first=True)
    for h, b in [
        ("Deconvolution > Bilinear:", "+13.3% gain at PCK@3px by learning how to upsample heatmaps."),
        ("Weighted Limb Loss:", "1.5× weight on wrists lifted wrist accuracy by +15.5%."),
        ("Letterbox Padding:", "Avoided body stretching, keeping squat knee angles accurate (+11.4°)."),
        ("Two-Stage Training:", "Freezing ResNet-50 for 4 warmup epochs kept ImageNet weights safe."),
    ]:
        bold_body(tf_abl, f"• {h}", b, hsize=11.5, bsize=11, sp=4)

    card(s_perf, Inches(6.85), Inches(3.85), Inches(5.65), Inches(2.80))
    tf_lim = textbox(s_perf, Inches(7.05), Inches(3.97), Inches(5.25), Inches(2.56))
    set_p(tf_lim, "Current Limitations & Future Work", size=15, bold=True, color=C_UPES_RED, first=True)
    for h, b in [
        ("Current Limits:", "Very dim rooms blur fast wrists; direct front views hide the back leg in lunges; baggy clothes soften joint edges."),
        ("Future Roadmap:", "Export PoseVision-16 to lightweight TFLite/ONNX for direct browser & mobile deployment, add 3D depth estimation, and expand to deadlifts, pushups, and planks."),
    ]:
        bold_body(tf_lim, f"• {h}", b, hsize=12, bsize=11.5, sp=6)

    # -------------------------------------------------------------------------
    # SLIDE 24 (Template idx 6): 24. References (All Literature + Model Citations)
    # -------------------------------------------------------------------------
    ref_slide = prs.slides[6]
    style_slide_title(ref_slide.shapes[0], "24. Academic & Technical References")
    normalize_template_footer(ref_slide)

    # Fix Thank You slide footer cleanly too
    normalize_template_footer(prs.slides[7])

    ref_box = textbox(ref_slide, Inches(0.95), Inches(1.48), Inches(11.45), Inches(5.20))
    refs = [
        "1. Andriluka, M., Pishchulin, L., Gehler, P., & Schiele, B. (2014). '2D Human Pose Estimation: New Benchmark and State of the Art.' IEEE CVPR.",
        "2. Lin, T. Y. et al. (2014). 'Microsoft COCO: Common Objects in Context.' European Conference on Computer Vision (ECCV).",
        "3. He, K., Zhang, X., Ren, S., & Sun, J. (2016). 'Deep Residual Learning for Image Recognition.' IEEE CVPR (ResNet-50).",
        "4. Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L. C. (2018). 'MobileNetV2: Inverted Residuals and Linear Bottlenecks.' IEEE CVPR.",
        "5. Xiao, B., Wu, H., & Wei, Y. (2018). 'Simple Baselines for Human Pose Estimation and Tracking.' ECCV (Deconvolution head).",
        "6. Newell, A., Yang, K., & Deng, J. (2016). 'Stacked Hourglass Networks for Human Pose Estimation.' ECCV.",
        "7. Roggio, F. et al. (2024) & Latyshev, M. et al. (2024). Pose estimation benchmarks & MediaPipe accuracy reviews in fitness and rehabilitation.",
        "8. Chen, S. & Yang, R. (2020); Raza, A. et al. (2023). Pose-based automated exercise assistance & physiotherapy form classification.",
        "9. Ko, W. et al. (2024) & Rao, S. et al. (2025). MultiPose Exercise Dataset (MPED) and proportion-aware deep squat evaluation.",
        "10. Ullah, S. et al. (2025), Lienardi & Tanuwijaya (2025), Yin et al. (2026, FLEX), & Heo et al. (2026). Angular DTW, LSTM & on-device exercise AI.",
    ]
    for idx, r in enumerate(refs):
        set_p(ref_box, r, size=11.5, color=C_TEXT, space_before=4 if idx > 0 else 0, first=(idx == 0))

    # -------------------------------------------------------------------------
    # CLEAN UP & REORDER SLIDES PROPERLY
    # -------------------------------------------------------------------------
    # Template original slides indices:
    #   0: Cover
    #   1: Title & Team (updated)
    #   2: Table of Contents (updated)
    #   3: 1. Introduction (updated)
    #   4: Duplicate 1. Introduction -> DELETE!
    #   5: 2. Problem Statement & Objectives (updated)
    #   6: 24. References (updated)
    #   7: THANK YOU
    #   8..end: All newly added slides (Sections 3 through 23)
    #
    # Target final order:
    #   [0, 1, 2, 3, 5] + [8..end] + [6, 7]  (and delete slide 4!)
    prs_elm = prs.part._element
    ns = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
    sldIdLst = prs_elm.find(f"{ns}sldIdLst")
    ids = list(sldIdLst)

    new_ids = ids[8:]
    desired_ids = [ids[0], ids[1], ids[2], ids[3], ids[5]] + new_ids + [ids[6], ids[7]]

    # Drop relationship for deleted slide index 4
    del_rId = ids[4].get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")

    for child in list(sldIdLst):
        sldIdLst.remove(child)
    for elem in desired_ids:
        sldIdLst.append(elem)

    prs.part.drop_rel(del_rId)

    prs.save(OUTPUT_PATH)
    print(f"Successfully generated unified report deck: {OUTPUT_PATH} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    build_report()
