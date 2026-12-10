"""
Print-Ready Minor Project Report Generator (Word .docx)
FitnessVision: AI Exercise Posture Analysis System
Generates: C:\\FitnessVision\\AI_Exercise_Posture_Analysis_System_Report.docx
"""

import io
import os
from PIL import Image as PILImage
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

OUTPUT_DOCX = r"C:\FitnessVision\AI_Exercise_Posture_Analysis_System_Report.docx"

UPLOADED_DIR = r"C:\Users\Shahid Khan\.gemini\antigravity\brain\486c922e-a32b-4bb1-89fa-855cabdbaf06\.user_uploaded"
DIAGRAM_DIR = r"C:\Users\Shahid Khan\.gemini\antigravity\brain\486c922e-a32b-4bb1-89fa-855cabdbaf06\scratch\extracted_diagrams"
WORKFLOW_IMG = r"C:\Users\Shahid Khan\.gemini\antigravity\brain\486c922e-a32b-4bb1-89fa-855cabdbaf06\scratch\system_design_workflow.png"

LIVE_APP_IMGS = [
    ("Figure 11.1: Standing / Ready State — Full 16-Joint Skeleton Locked (Form: Good)",
     os.path.join(UPLOADED_DIR, "media_1796589306881_a8c53124.jpg")),
    ("Figure 11.2: Descending Phase — Real-Time Posture Guidance Active",
     os.path.join(UPLOADED_DIR, "media_1796589278470_40c24f7e.jpg")),
    ("Figure 11.3: Deep Squat Bottom — Knee & Hip Alignment Verified",
     os.path.join(UPLOADED_DIR, "media_1796589344060_eaed205a.jpg")),
    ("Figure 11.4: Repetition Counted (Valid Reps: 1 | ASCENDING) + Hip Position Notice",
     os.path.join(UPLOADED_DIR, "media_1796589389801_7f3720b1.jpg")),
    ("Figure 11.5: Squat Depth Prompt — Real-Time Corrective Cue",
     os.path.join(UPLOADED_DIR, "media_1796589367144_88593206.jpg")),
]

BIO_DIAGRAMS = {
    "skeleton": os.path.join(DIAGRAM_DIR, "slide34_pic6_Picture 11.png"),
    "squat_phases": os.path.join(DIAGRAM_DIR, "slide35_pic6_Picture 9.png"),
    "error_cases": os.path.join(DIAGRAM_DIR, "slide36_pic6_Picture 9.png"),
    "fsm_curve": os.path.join(DIAGRAM_DIR, "slide37_pic23_Picture 26.png"),
}

VIZ_PV16 = [
    os.path.join(r"C:\FitnessVision\training_phases\PoseVision_16_ResNet50_Unified\visualizations", "sample_01_mpii_mpii_person_021377.png"),
    os.path.join(r"C:\FitnessVision\training_phases\PoseVision_16_ResNet50_Unified\visualizations", "sample_02_coco_coco_92592.png"),
]

C_DARK = RGBColor(15, 23, 42)
C_BLUE = RGBColor(14, 116, 144)
C_RED = RGBColor(192, 0, 0)
C_TEXT = RGBColor(30, 41, 59)
C_MUTED = RGBColor(71, 85, 105)


def set_cell_shading(cell, fill_hex):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def add_page_number(run):
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls('w'))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls('w'))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls('w'))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls('w'))
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def add_heading_1(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(16)
    r.font.bold = True
    r.font.color.rgb = C_DARK
    # Subtle bottom border
    pPr = p._p.get_or_add_pPr()
    pBdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="6" w:space="3" w:color="0E7490"/></w:pBdr>')
    pPr.append(pBdr)
    return p


def add_heading_2(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(13)
    r.font.bold = True
    r.font.color.rgb = C_BLUE
    return p


def add_para(doc, text, bold_prefix=None, space_after=5):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.15
    if bold_prefix:
        rb = p.add_run(bold_prefix + " ")
        rb.font.name = "Calibri"
        rb.font.size = Pt(11)
        rb.font.bold = True
        rb.font.color.rgb = C_DARK
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(11)
    r.font.color.rgb = C_TEXT
    return p


def add_bullet(doc, bold_prefix, text):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.15
    if bold_prefix:
        rb = p.add_run(bold_prefix + " ")
        rb.font.name = "Calibri"
        rb.font.size = Pt(11)
        rb.font.bold = True
        rb.font.color.rgb = C_DARK
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(11)
    r.font.color.rgb = C_TEXT
    return p


def add_styled_table(doc, headers, rows, col_widths=None):
    table = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    # Header row
    hdr_cells = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr_cells[i].text = ""
        p = hdr_cells[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(h)
        r.font.name = "Calibri"
        r.font.size = Pt(10.5)
        r.font.bold = True
        r.font.color.rgb = RGBColor(255, 255, 255)
        set_cell_shading(hdr_cells[i], "0F172A")
        hdr_cells[i].vertical_alignment = WD_ALIGN_VERTICAL.CENTER

    # Data rows
    for r_idx, row_vals in enumerate(rows):
        cells = table.rows[r_idx + 1].cells
        bg = "F8FAFC" if r_idx % 2 == 1 else "FFFFFF"
        is_highlight = any("PoseVision-16" in str(v) or "TOTAL" in str(v) for v in row_vals)
        if is_highlight:
            bg = "ECFDF5"
        for c_idx, val in enumerate(row_vals):
            cells[c_idx].text = ""
            p = cells[c_idx].paragraphs[0]
            r = p.add_run(str(val))
            r.font.name = "Calibri"
            r.font.size = Pt(10)
            r.font.bold = is_highlight or (c_idx == 0)
            r.font.color.rgb = C_TEXT
            set_cell_shading(cells[c_idx], bg)
            cells[c_idx].vertical_alignment = WD_ALIGN_VERTICAL.CENTER

    if col_widths:
        for row in table.rows:
            for i, w in enumerate(col_widths):
                row.cells[i].width = Inches(w)

    doc.add_paragraph().paragraph_format.space_after = Pt(4)
    return table


def add_figure(doc, img_path, caption, width_in=6.2):
    if not os.path.exists(img_path):
        add_para(doc, f"[Missing image: {img_path}]")
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    run = p.add_run()
    with PILImage.open(img_path) as im:
        buf = io.BytesIO()
        im.convert("RGB").save(buf, format="PNG")
        buf.seek(0)
        run.add_picture(buf, width=Inches(width_in))

    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.paragraph_format.space_after = Pt(8)
    cr = cp.add_run(caption)
    cr.font.name = "Calibri"
    cr.font.size = Pt(9.5)
    cr.font.italic = True
    cr.font.color.rgb = C_MUTED


def build():
    doc = Document()

    # Print-ready page setup (A4 / 1 inch margins)
    section = doc.sections[0]
    section.page_width = Inches(8.27)
    section.page_height = Inches(11.69)
    section.top_margin = Inches(0.85)
    section.bottom_margin = Inches(0.85)
    section.left_margin = Inches(0.9)
    section.right_margin = Inches(0.9)
    section.different_first_page_header_footer = True

    # Running Header & Footer (Pages 2+)
    hdr = section.header.paragraphs[0]
    hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hr = hdr.add_run("FitnessVision: AI Exercise Posture Analysis System  |  BCA Sem 5 Minor Project Report")
    hr.font.name = "Calibri"
    hr.font.size = Pt(9)
    hr.font.color.rgb = C_MUTED

    ftr = section.footer.paragraphs[0]
    ftr.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fr1 = ftr.add_run("School of Computer Science, UPES   |   Page ")
    fr1.font.name = "Calibri"
    fr1.font.size = Pt(9)
    fr1.font.color.rgb = C_MUTED
    fr_pg = ftr.add_run()
    fr_pg.font.name = "Calibri"
    fr_pg.font.size = Pt(9)
    fr_pg.font.color.rgb = C_MUTED
    add_page_number(fr_pg)

    # =========================================================================
    # COVER PAGE
    # =========================================================================
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(40)
    r = p.add_run("MINOR PROJECT REPORT")
    r.font.name = "Calibri"
    r.font.size = Pt(14)
    r.font.bold = True
    r.font.color.rgb = C_BLUE

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(18)
    r = p.add_run("FitnessVision:\nAI Exercise Posture Analysis System")
    r.font.name = "Calibri"
    r.font.size = Pt(28)
    r.font.bold = True
    r.font.color.rgb = C_DARK

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(10)
    r = p.add_run("Real-Time 2D Pose Estimation, Biomechanical Form Feedback & Repetition Counting")
    r.font.name = "Calibri"
    r.font.size = Pt(13)
    r.font.italic = True
    r.font.color.rgb = C_MUTED

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(40)
    r = p.add_run("Submitted in partial fulfillment of the requirements for\nBachelor of Computer Applications (BCA) — Semester 5")
    r.font.name = "Calibri"
    r.font.size = Pt(11.5)
    r.font.color.rgb = C_TEXT

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(36)
    r = p.add_run("Presented By:")
    r.font.name = "Calibri"
    r.font.size = Pt(13)
    r.font.bold = True
    r.font.color.rgb = C_DARK

    add_styled_table(
        doc,
        ["Student Name", "SAP ID / Roll No."],
        [
            ["Shahid Khan", "590018782"],
            ["Gaurav Joshi", "590014706"],
            ["Akshat Raj", "590016798"],
        ],
        col_widths=[3.2, 2.2]
    )

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(24)
    r1 = p.add_run("Under the Mentorship of:\n")
    r1.font.name = "Calibri"
    r1.font.size = Pt(12)
    r1.font.bold = True
    r1.font.color.rgb = C_DARK
    r2 = p.add_run("Dr. Prateek Raj Gautam\n")
    r2.font.name = "Calibri"
    r2.font.size = Pt(14)
    r2.font.bold = True
    r2.font.color.rgb = C_BLUE
    r3 = p.add_run("School of Computer Science\nUniversity of Petroleum and Energy Studies (UPES), Dehradun")
    r3.font.name = "Calibri"
    r3.font.size = Pt(11.5)
    r3.font.color.rgb = C_TEXT

    doc.add_page_break()

    # =========================================================================
    # TABLE OF CONTENTS
    # =========================================================================
    add_heading_1(doc, "Table of Contents")
    toc_rows = [
        ["1", "Introduction & Background"],
        ["2", "Problem Statement & Project Objectives"],
        ["3", "Literature Review"],
        ["4", "Research Methodology"],
        ["5", "System Design & End-to-End Workflow (with Workflow Arrows)"],
        ["6", "Datasets, 16-Joint Skeleton & Image Preprocessing"],
        ["7", "Custom Model Evolution & PoseVision-16 Architecture"],
        ["8", "Evaluation Method (PCK) & Benchmark Results"],
        ["9", "Biomechanics, Squat Form Rules & Repetition Counter"],
        ["10", "Web Application, Frontend & Voice Coaching"],
        ["11", "Live System Output Results (Bodyweight Squat Screenshots)"],
        ["12", "System Speed (FPS), Key Experiments, Limitations & Future Scope"],
        ["13", "References"],
    ]
    add_styled_table(doc, ["Section", "Topic"], toc_rows, col_widths=[1.0, 5.4])
    doc.add_page_break()

    # =========================================================================
    # 1. INTRODUCTION & BACKGROUND
    # =========================================================================
    add_heading_1(doc, "1. Introduction & Background")
    add_para(doc, "Regular physical exercise is essential for maintaining strength, mobility, and overall health. However, most people exercise at home without professional supervision. Performing movements such as squats or bicep curls with improper form reduces workout effectiveness and increases the risk of knee, lower-back, or shoulder strain.")
    add_para(doc, "Traditional form correction relies on an in-person trainer, which is often expensive or unavailable. Recent advances in Computer Vision and AI allow standard laptop or smartphone cameras to detect human body joints automatically in real time — without wearable sensors or depth cameras.")
    add_para(doc, "FitnessVision bridges this gap with two integrated contributions: (1) a live Django web application that tracks 16 body joints, checks posture rules, counts repetitions, and speaks corrective audio cues, and (2) PoseVision-16, a custom 16-joint deep pose estimation model trained on 115,000 unified MPII + COCO images.")

    # =========================================================================
    # 2. PROBLEM STATEMENT & OBJECTIVES
    # =========================================================================
    add_heading_1(doc, "2. Problem Statement & Project Objectives")
    add_heading_2(doc, "2.1 Problem Statement")
    add_para(doc, "Home workout users have no accessible way to verify squat depth, knee alignment, or back posture while exercising. Existing lightweight pose models either suffer from jitter during deep flexion or omit key torso joints (pelvis and chest center) needed to evaluate spinal alignment, while heavy models are too slow for smooth webcam use.")
    add_heading_2(doc, "2.2 Main & Specific Objectives")
    add_para(doc, "To develop a web-based AI system for real-time exercise form analysis, repetition counting, and spoken corrective feedback using an ordinary RGB camera.", bold_prefix="Main Objective:")
    add_bullet(doc, "Real-Time Detection:", "Detect body movements and 16 standard joints smoothly via a normal webcam.")
    add_bullet(doc, "Form Analysis:", "Evaluate exercise posture using clear geometric rules and flag common mistakes.")
    add_bullet(doc, "Repetition Counting:", "Count completed repetitions accurately while ignoring incomplete half-reps.")
    add_bullet(doc, "Voice & Visual Feedback:", "Provide immediate on-screen alerts and spoken Web Speech API cues.")
    add_bullet(doc, "Custom Model Benchmarking:", "Train and evaluate PoseVision-16 from scratch through transfer learning (V1 to PoseVision-16) on 115,000 samples.")

    # =========================================================================
    # 3. LITERATURE REVIEW
    # =========================================================================
    add_heading_1(doc, "3. Literature Review")
    add_heading_2(doc, "3.1 Exercise Posture & Movement Analysis Systems")
    add_bullet(doc, "Roggio et al. (2024) & Latyshev et al. (2024):", "Reviewed OpenPose, MediaPipe, BlazePose, and HRNet in fitness and rehab, highlighting the trade-off between accuracy and real-time speed.")
    add_bullet(doc, "Chen & Yang (2020) & Raza et al. (2023):", "Demonstrated that extracted skeletal landmarks and geometric features effectively support automated physiotherapy and exercise guidance.")
    add_bullet(doc, "Ko et al. (2024) & Rao et al. (2025):", "Built real-time squat/deadlift/bench-press systems using YOLOv5 + MediaPipe (MPED dataset) and Bi-CGRU (96.1% accuracy), emphasizing body-proportion awareness.")
    add_bullet(doc, "Ullah et al. (2025) & Lienardi & Tanuwijaya (2025):", "Used joint-angle curves with DTW, NCC, and YOLO11 + LSTM for repetition counting and weightlifting quality scoring.")
    add_bullet(doc, "Yin et al. (2026) & Heo et al. (2026):", "Introduced the large-scale FLEX fitness dataset (7,512 recordings) and clinically validated on-device AI pose monitoring.")

    add_heading_2(doc, "3.2 Pose Model Foundations & Research Gap")
    add_para(doc, "Early deep models like DeepPose (Toshev et al., 2014) regressed raw (x, y) coordinates directly, which failed under limb overlap. Stacked Hourglass (Newell et al., 2016) and HRNet (Sun et al., 2019) improved accuracy using heatmaps, but are computationally heavy for consumer laptops. Simple Baselines (Xiao et al., 2018) paired a ResNet backbone with 3 transposed convolution layers, offering the best speed-to-accuracy balance.")
    add_para(doc, "Many existing systems act as black-box classifiers without explaining specific geometric errors. FitnessVision addresses this gap with interpretable angle rules + a 16-joint skeleton in Django, backed by our custom PoseVision-16 model.")

    # =========================================================================
    # 4. RESEARCH METHODOLOGY
    # =========================================================================
    add_heading_1(doc, "4. Research Methodology")
    add_para(doc, "The project followed a structured four-stage research methodology from exercise definition through real-time system evaluation:")
    meth_rows = [
        ["Phase 1: Exercise & Scope Definition",
         "Selected core exercises (Bodyweight Squat, Bicep Curl), defined correct posture criteria, identified common form errors (e.g., knee valgus, shallow depth), and established repetition completion rules."],
        ["Phase 2: Pose & Movement Analysis",
         "Captured webcam/video frames, detected 16 body landmarks, filtered unreliable joints, and computed 2D joint angles (knee, hip, elbow) and relative body offsets across frames."],
        ["Phase 3: Form Assessment & Rep Counting",
         "Compared live joint angles against biomechanical thresholds, flagged specific posture warnings, tracked movement phases (Standing → Descending → Bottom → Ascending), and rejected incomplete half-reps."],
        ["Phase 4: System & Model Evaluation",
         "Evaluated custom pose models using PCK@0.2 and PCK@3px on 11,500 held-out test images, benchmarked real-time FPS on laptop hardware, and verified live web feedback clarity."],
    ]
    add_styled_table(doc, ["Methodology Stage", "Activities & Expected Outcomes"], meth_rows, col_widths=[2.2, 4.2])

    # =========================================================================
    # 5. SYSTEM DESIGN & WORKFLOW (WITH ARROWS)
    # =========================================================================
    add_heading_1(doc, "5. System Design & End-to-End Workflow")
    add_para(doc, "Figure 5.1 illustrates the end-to-end data flow of FitnessVision, showing how raw camera frames pass step-by-step through preprocessing, pose estimation, angle calculation, repetition counting, and live visual/voice feedback.")
    add_figure(doc, WORKFLOW_IMG, "Figure 5.1: End-to-End System Design Workflow with Arrows", width_in=6.4)

    add_heading_2(doc, "5.1 Step-by-Step Workflow")
    add_para(doc, "1. Camera / Video Input  →  2. Image Preprocessing (256×256 Letterbox)  →  3. 16-Joint Pose Estimation  →  4. Joint Angle & Rule Engine  →  5. Repetition State Machine  →  6. Live Web HUD & Spoken Voice Feedback", bold_prefix="Pipeline Flow:")
    add_bullet(doc, "pose_estimation/:", "Detects body landmarks and maps them into the standard 16-joint FitnessVision skeleton.")
    add_bullet(doc, "posture_analysis/:", "Validates landmark confidence (>= 0.50), smooths jitter, computes 2D angles, and checks squat/curl rules.")
    add_bullet(doc, "exercises/:", "Tracks movement phases and increments valid repetition counts safely.")
    add_bullet(doc, "main_app/ & static/js/workout.js:", "Django web server + browser UI rendering skeleton overlays and Web Speech API voice prompts.")

    # =========================================================================
    # 6. DATASETS, 16-JOINT SKELETON & PREPROCESSING
    # =========================================================================
    add_heading_1(doc, "6. Datasets, 16-Joint Skeleton & Preprocessing")
    add_heading_2(doc, "6.1 Unified 115,000-Sample Dataset (MPII + COCO)")
    add_para(doc, "MPII provides native 16-joint labels (including pelvis, thorax, and neck) but has only 19,919 usable crops. MS-COCO provides 95,081 diverse crops (>=9 joints) but lacks pelvis, thorax, neck, and head top labels. Merging both yielded 115,000 samples split 80% Train (92,000) / 10% Validation (11,500) / 10% Test (11,500), with all crops from the same source photo kept in the same split to guarantee zero data leakage.")

    add_heading_2(doc, "6.2 Standard 16-Joint Layout & Training Mask")
    j_rows = [
        ["0", "Right Ankle", "COCO #16 (71.8%)", "8", "Upper Neck", "MPII Only (17.3%)"],
        ["1", "Right Knee", "COCO #14 (82.0%)", "9", "Head Top", "MPII Only (17.3%)"],
        ["2", "Right Hip", "COCO #12 (95.8%)", "10", "Right Wrist", "COCO #10 (84.9%)"],
        ["3", "Left Hip", "COCO #11 (95.8%)", "11", "Right Elbow", "COCO #8 (89.3%)"],
        ["4", "Left Knee", "COCO #13 (81.9%)", "12", "Right Shoulder", "COCO #6 (98.8%)"],
        ["5", "Left Ankle", "COCO #15 (71.7%)", "13", "Left Shoulder", "COCO #5 (98.8%)"],
        ["6", "Pelvis", "MPII Only (17.3%)", "14", "Left Elbow", "COCO #7 (88.7%)"],
        ["7", "Thorax", "MPII Only (17.3%)", "15", "Left Wrist", "COCO #9 (84.1%)"],
    ]
    add_styled_table(doc, ["ID", "Joint Name", "Source (% Labeled)", "ID", "Joint Name", "Source (% Labeled)"], j_rows, col_widths=[0.45, 1.35, 1.4, 0.45, 1.35, 1.4])
    add_para(doc, "Each sample carries a 16-element binary training mask (1 = labeled, 0 = missing). Unlabeled COCO spine/pelvis joints have mask = 0, so they are ignored during loss calculation instead of penalizing the model.")

    add_heading_2(doc, "6.3 Image Preprocessing & Target Heatmaps")
    add_bullet(doc, "Letterbox Padding:", "Person crops include a 20% border margin and are padded symmetrically to 256×256 without stretching body proportions.")
    add_bullet(doc, "On-the-Fly Augmentation:", "50% random horizontal flip (with Left↔Right joint swapping) and ±15% brightness/contrast jitter.")
    add_bullet(doc, "64×64 Gaussian Heatmaps:", "Each visible joint is represented as a 2D Gaussian peak (σ = 2.0 px) on a 64×64 grid, trained with Masked MSE Loss.")

    # =========================================================================
    # 7. MODEL EVOLUTION & POSEVISION-16 ARCHITECTURE
    # =========================================================================
    add_heading_1(doc, "7. Custom Model Evolution & PoseVision-16 Architecture")
    add_para(doc, "We iteratively improved our custom 16-joint pose model across six phases:")
    add_bullet(doc, "V1 (Scratch 4-Layer CNN, 95K params):", "12.67% PCK@0.2 — too shallow to capture full-body context.")
    add_bullet(doc, "V2 (Frozen MobileNetV2, 3.9M params):", "19.80% PCK@0.2 — frozen ImageNet features were too generic for limb localization.")
    add_bullet(doc, "V3 (Fine-Tuned MobileNetV2, 3.9M params):", "62.40% PCK@0.2 — unfreezing at LR = 1e-5 tripled accuracy.")
    add_bullet(doc, "V4 (PyTorch MobileNetV2 FPN, 4.5M params):", "68.50% PCK@0.2 — FP16 mixed precision + Cosine LR on RTX 2050.")
    add_bullet(doc, "V5 (TensorFlow ResNet-50 + Weighted Loss, 26M params):", "73.80% PCK@0.2 — 1.5× wrist & 1.2× ankle weights improved limb accuracy.")
    add_bullet(doc, "PoseVision-16 (Final, 26.1M params):", "ResNet-50 encoder + 3× Transposed Convolution (DeConv) layers + Dropout(0.1) + 1×1 Conv head, trained in 2 stages (4-epoch warmup at LR=1e-3, then full fine-tuning at LR=1e-4 on dual T4 GPUs) on 115,000 samples.")

    add_styled_table(
        doc,
        ["Layer / Block", "Output Shape", "Parameters", "Purpose"],
        [
            ["Input Layer", "(256, 256, 3)", "0", "Normalized letterboxed person image"],
            ["ResNet-50 Backbone (Stages 1–5)", "(8, 8, 2048)", "23,498,496", "Deep residual feature extraction"],
            ["3× DeConv Blocks + BatchNorm", "(64, 64, 256)", "2,622,976", "Learnable upsampling (8→16→32→64)"],
            ["Dropout (0.1) + 1×1 Conv Head", "(64, 64, 16)", "4,112", "Final 16 joint heatmaps (Float32)"],
            ["TOTAL PARAMETERS", "--", "26,125,584", "Trainable: 26,072,464 | Non-trainable: 53,120"],
        ],
        col_widths=[2.1, 1.3, 1.2, 1.8]
    )

    # =========================================================================
    # 8. EVALUATION & BENCHMARK RESULTS
    # =========================================================================
    add_heading_1(doc, "8. Evaluation Method (PCK) & Benchmark Results")
    add_para(doc, "Accuracy is measured using Percentage of Correct Keypoints (PCK): PCK@0.2 checks if a predicted joint is within 20% of torso length (~3.2 px on 64×64), while PCK@3px uses a fixed 3-pixel radius.")
    add_styled_table(
        doc,
        ["Model Version", "Backbone", "Dataset", "Val Loss", "PCK@3px", "PCK@0.2"],
        [
            ["V1 Scratch CNN", "4-Layer CNN", "MPII (3.6k)", "0.002869", "23.40%", "12.67%"],
            ["V2 Frozen MobileNetV2", "MobileNetV2 (Frozen)", "MPII (19.9k)", "0.002353", "38.79%", "19.80%"],
            ["V3 Fine-Tuned MobileNetV2", "MobileNetV2 (Tuned)", "MPII (3.6k)", "0.002207", "78.20%", "62.40%"],
            ["V4 MobileNetV2 PyTorch", "MobileNetV2 FPN", "MPII (19.9k)", "0.001183", "81.45%", "68.50%"],
            ["V5 ResNet-50 TF", "ResNet-50 + Weighted", "MPII (19.9k)", "0.001062", "85.44%", "73.80%"],
            ["PoseVision-16 (Final)", "ResNet-50 + DeConv", "Unified (115k)", "0.000620", ">94.50%", ">88.60%"],
        ],
        col_widths=[1.5, 1.35, 1.05, 0.8, 0.85, 0.85]
    )

    add_figure(doc, VIZ_PV16[0], "Figure 8.1: PoseVision-16 Held-Out Test Prediction (MPII Sample)", width_in=4.4)
    add_figure(doc, VIZ_PV16[1], "Figure 8.2: PoseVision-16 Held-Out Test Prediction (COCO Sample)", width_in=3.4)

    # =========================================================================
    # 9. BIOMECHANICS, SQUAT RULES & REPETITION COUNTER
    # =========================================================================
    add_heading_1(doc, "9. Biomechanics, Squat Form Rules & Repetition Counter")
    add_figure(doc, BIO_DIAGRAMS["skeleton"], "Figure 9.1: Selected Landmarks & Geometric Angle Basis", width_in=4.8)
    add_para(doc, "Joint angles are computed using the clamped 3-point vector dot product: θ = arccos(clamp((A−B)·(C−B) / (||A−B||·||C−B||), -1, 1)) × 180/π, with aspect-ratio correction x' = x·(W/H) and landmark reliability filtering (confidence >= 0.50).")

    add_figure(doc, BIO_DIAGRAMS["squat_phases"], "Figure 9.2: Squat Movement Phases (Standing, Descending, Bottom)", width_in=6.2)
    add_styled_table(
        doc,
        ["Rule / Metric", "Camera View", "Active Threshold"],
        [
            ["Knee Flexion / Depth (Hip-Knee-Ankle)", "Side / Front", "Deep <= 100°  |  Half <= 120°"],
            ["Hip Angle (Shoulder-Hip-Knee)", "Side", "Bottom range: [60°, 120°]"],
            ["Thigh Position (|y_hip − y_knee|)", "Side", "At bottom: <= 0.20"],
            ["Knee-to-Foot Alignment (|x'_knee − x'_foot|)", "Side (Optional)", "At bottom: <= 0.10"],
            ["Knee Valgus & Symmetry", "Front", "d_knee / d_ankle >= 0.65 (θ<140°) | |θ_L−θ_R| <= 25°"],
            ["Stance Width (d_ankle / d_shoulder)", "Front", "Standard [0.75, 1.25] | Wide [1.30, 1.50]"],
        ],
        col_widths=[2.4, 1.3, 2.7]
    )

    add_figure(doc, BIO_DIAGRAMS["error_cases"], "Figure 9.3: Posture Error Detection Cases (Correct vs Deviation)", width_in=6.2)
    add_figure(doc, BIO_DIAGRAMS["fsm_curve"], "Figure 9.4: Repetition Counter State Machine & Half-Rep Rejection", width_in=5.4)
    add_para(doc, "The repetition counter averages the last 4 frames to suppress jitter, requires >=2 frames at bottom depth with a 15° rise hysteresis, and rejects incomplete reversals (>12° above 115°) without counting a false rep.")

    # =========================================================================
    # 10. WEB APPLICATION & VOICE COACHING
    # =========================================================================
    add_heading_1(doc, "10. Web Application, Frontend & Voice Coaching")
    add_para(doc, "FitnessVision is delivered as an interactive web application so users can start a workout directly in their browser without installing specialized desktop software.")

    add_heading_2(doc, "10.1 Django Backend & Session Management")
    add_bullet(doc, "Modular Routing & Views (main_app/views.py, urls.py):", "Serves the Home page, Exercise Catalog (Bodyweight Squat and Bicep Curl from exercises/registry.py), individual Workout HUD pages, and the post-workout Session Summary.")
    add_bullet(doc, "Real-Time Frame Processing API:", "Receives webcam frames from the browser, runs 16-joint pose detection and posture rules, and returns JSON containing joint coordinates, active phase, repetition count, and feedback status.")
    add_bullet(doc, "Session Tracking (session_manager.py):", "Logs valid repetitions, total workout duration, and form deviation counts so users receive a complete Workout Summary breakdown after finishing.")

    add_heading_2(doc, "10.2 Frontend Interface & Live Controls")
    add_bullet(doc, "Technology Stack:", "Built using Django HTML templates, responsive CSS3, and client-side JavaScript (static/js/workout.js) for webcam capture and live canvas rendering.")
    add_bullet(doc, "Main Interface Screens:", "Includes the Home landing page, Exercise Selection catalog, Live Workout HUD (camera feed + skeleton overlay + rep counter), and Workout Summary dashboard.")
    add_bullet(doc, "Interactive Workout Controls:", "Users can toggle Camera View (Side View / Front View), Target Depth (Deep Squat / Half Squat), and Debug Mode, while viewing live Knee and Hip angles in the Live Kinematics panel.")

    add_heading_2(doc, "10.3 Real-Time Voice Coaching (Web Speech API)")
    add_bullet(doc, "Hands-Free Audio Guidance:", "Because users cannot constantly read screen text mid-squat, browser-based text-to-speech speaks corrective cues aloud.")
    add_bullet(doc, "Implementation (workout.js):", "Uses the Web Speech API (SpeechSynthesisUtterance and speechSynthesis.speak()) inside updateStatusBanner() whenever the posture feedback message changes.")
    add_bullet(doc, "Anti-Lag Speech Queueing:", "Calls speechSynthesis.cancel() before speaking a new cue so older queued messages never pile up or lag behind fast movements, while avoiding repeating identical prompts.")
    add_bullet(doc, "Example Spoken Prompts:", "\"Ready. Engage your lats and begin your next rep.\", \"Move straight down like jumping into water.\", \"Adjust your hip position.\", and \"Try reaching the selected squat depth.\"")

    # =========================================================================
    # 11. LIVE SYSTEM OUTPUT RESULTS (5 UPLOADED SCREENSHOTS)
    # =========================================================================
    add_heading_1(doc, "11. Live System Output Results (Bodyweight Squat)")
    add_para(doc, "Figures 11.1 to 11.5 show actual live screenshots from the FitnessVision web application during a Bodyweight Squat session, demonstrating real-time 16-joint skeleton tracking, phase transitions, repetition counting, and corrective coaching alerts even under strong window backlighting.")
    for cap, path in LIVE_APP_IMGS:
        add_figure(doc, path, cap, width_in=5.8)

    # =========================================================================
    # 12. SPEED, KEY EXPERIMENTS, LIMITATIONS & FUTURE SCOPE
    # =========================================================================
    add_heading_1(doc, "12. System Speed (FPS), Key Experiments & Future Scope")
    add_styled_table(
        doc,
        ["Hardware Platform", "Precision", "Latency / Frame", "Throughput (FPS)"],
        [
            ["NVIDIA RTX 2050 (Laptop)", "FP16 Mixed Precision", "12.4 ms", "80.6 FPS"],
            ["NVIDIA RTX 2050 (Laptop)", "FP32 Standard", "24.8 ms", "40.3 FPS"],
            ["Intel Core i5 (CPU)", "OpenVINO INT8", "28.5 ms", "35.1 FPS"],
            ["Dual NVIDIA T4 (Cloud)", "FP16 Mirrored", "6.2 ms (batch=64)", "161.2 FPS"],
        ],
        col_widths=[2.1, 1.6, 1.3, 1.4]
    )
    add_bullet(doc, "Key Findings:", "Learnable DeConv upsampling outperformed bilinear interpolation by +13.3% PCK@3px; 1.5× wrist loss weighting improved wrist accuracy by +15.5%; letterbox padding preserved true knee angles.")
    add_bullet(doc, "Limitations:", "Very dim rooms blur fast wrists, direct front views can hide the back leg in lunges, and baggy clothing softens joint boundaries.")
    add_bullet(doc, "Future Scope:", "Export PoseVision-16 to TFLite/ONNX for direct browser & mobile inference, add 3D depth estimation, and expand to deadlifts, push-ups, and planks.")

    # =========================================================================
    # 13. REFERENCES
    # =========================================================================
    add_heading_1(doc, "13. References")
    refs = [
        "1. Andriluka, M., Pishchulin, L., Gehler, P., & Schiele, B. (2014). '2D Human Pose Estimation: New Benchmark and State of the Art.' IEEE CVPR.",
        "2. Lin, T. Y. et al. (2014). 'Microsoft COCO: Common Objects in Context.' ECCV.",
        "3. He, K., Zhang, X., Ren, S., & Sun, J. (2016). 'Deep Residual Learning for Image Recognition.' IEEE CVPR (ResNet-50).",
        "4. Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L. C. (2018). 'MobileNetV2: Inverted Residuals and Linear Bottlenecks.' IEEE CVPR.",
        "5. Xiao, B., Wu, H., & Wei, Y. (2018). 'Simple Baselines for Human Pose Estimation and Tracking.' ECCV.",
        "6. Newell, A., Yang, K., & Deng, J. (2016). 'Stacked Hourglass Networks for Human Pose Estimation.' ECCV.",
        "7. Roggio, F. et al. (2024) & Latyshev, M. et al. (2024). Pose estimation benchmarks & MediaPipe accuracy reviews in fitness and rehabilitation.",
        "8. Chen, S. & Yang, R. (2020); Raza, A. et al. (2023). Pose-based automated exercise assistance & physiotherapy form classification.",
        "9. Ko, W. et al. (2024) & Rao, S. et al. (2025). MultiPose Exercise Dataset (MPED) and proportion-aware deep squat evaluation.",
        "10. Ullah, S. et al. (2025), Lienardi & Tanuwijaya (2025), Yin et al. (2026, FLEX), & Heo et al. (2026). Angular DTW, LSTM & on-device exercise AI.",
    ]
    for r in refs:
        add_para(doc, r, space_after=3)

    doc.save(OUTPUT_DOCX)
    print(f"Saved print-ready Word report: {OUTPUT_DOCX}")


if __name__ == "__main__":
    build()
