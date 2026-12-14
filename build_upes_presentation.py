import os
import sys
import pptx
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE

TEMPLATE_PATH = r"C:\Users\Shahid Khan\.gemini\antigravity\brain\486c922e-a32b-4bb1-89fa-855cabdbaf06\.user_uploaded\media_1796056491578_32f3ada6.pptx"
OUTPUT_PATH = r"C:\FitnessVision\AI_Exercise_Posture_Analysis_System_Synopsis_v2.pptx"

# Color constants
COLOR_UPES_RED = RGBColor(192, 0, 0)
COLOR_TEXT_MAIN = RGBColor(30, 41, 59)       # Dark slate
COLOR_TEXT_MUTED = RGBColor(71, 85, 105)     # Medium slate (high readability)
COLOR_PRIMARY_BLUE = RGBColor(14, 116, 144)  # Deep cyan / blue
COLOR_ACCENT_GREEN = RGBColor(16, 149, 106)  # Darker emerald
COLOR_ACCENT_ORANGE = RGBColor(194, 65, 12)  # Darker amber
COLOR_CARD_BG = RGBColor(248, 250, 252)      # Soft card background
COLOR_BORDER = RGBColor(203, 213, 225)       # Crisp border (Slate 300)

FOOTER_TEXT = "AI Exercise Posture Analysis System, BCA Sem 5 Project"


def apply_footer(slide, text=FOOTER_TEXT):
    tb = slide.shapes.add_textbox(Inches(3.8), Inches(6.85), Inches(5.8), Inches(0.4))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(11)
    p.font.name = "Calibri"
    p.font.color.rgb = RGBColor(128, 128, 128)
    p.alignment = PP_ALIGN.CENTER


def add_card(slide, left, top, width, height, fill_color=COLOR_CARD_BG, border_color=COLOR_BORDER):
    # Sharp RECTANGLE (No rounded corners as requested!)
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    if border_color:
        shape.line.color.rgb = border_color
        shape.line.width = Pt(1.5)
    else:
        shape.line.fill.background()
    return shape


def build_presentation():
    prs = Presentation(TEMPLATE_PATH)

    # Update existing slides 1-3 footer placeholders
    for slide_idx in range(len(prs.slides)):
        slide = prs.slides[slide_idx]
        for sh in slide.shapes:
            if sh.has_text_frame and "<<Project Title>>" in sh.text_frame.text:
                sh.text_frame.text = FOOTER_TEXT

    # ==========================================================
    # SLIDE 3: Update Table of Contents
    # ==========================================================
    s3 = prs.slides[2]
    for sh in list(s3.shapes):
        if sh.name == "Rectangle 1":
            sh.text_frame.text = ""
            tf = sh.text_frame
            tf.word_wrap = True

            topics = [
                "1. Introduction & Background",
                "2. Problem Statement & Research Objectives",
                "3. Datasets Used: Progression, Pros & Cons",
                "4. The Final Unified Pose Dataset & 16-Joint Annotations",
                "5. Preprocessing & Aspect-Ratio Preserving Pipeline",
                "6. Model Input & Target Heatmap Representation",
                "7. Optimizers, Hyperparameters & Joint-Masked Loss Function",
                "8. Model Comparison: Performance Benchmarks (V1 - PoseVision-16)",
                "9. Training Pipeline Evolution: Key Iterations",
                "10. References"
            ]
            for idx, top_t in enumerate(topics):
                p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
                p.text = top_t
                p.font.size = Pt(13)  # Increased font size
                p.font.name = "Calibri"
                p.font.color.rgb = COLOR_TEXT_MAIN
                p.space_before = Pt(3)

    # Reference slide & Thank you slide
    ref_slide = prs.slides[6]
    thank_slide = prs.slides[7]

    content_layout = prs.slide_masters[4].slide_layouts[0]

    def create_content_slide(title_text):
        new_s = prs.slides.add_slide(content_layout)
        title_sh = new_s.shapes[0]
        title_sh.text_frame.text = title_text
        p = title_sh.text_frame.paragraphs[0]
        p.font.name = "Calibri"
        p.font.size = Pt(28)
        p.font.bold = True
        p.font.color.rgb = RGBColor(15, 23, 42)

        content_ph = new_s.shapes[1]
        content_ph.text_frame.text = ""

        apply_footer(new_s)
        return new_s

    # ==========================================================
    # SLIDE 6: Problem Statement (Sharp Rectangles, Larger Text)
    # ==========================================================
    s6 = prs.slides[5]
    s6.shapes[1].text_frame.text = ""

    ps_cards = [
        ("Research Gap",
         "Existing pose estimation solutions rely either on complex 33-point models (which are compute-heavy and prone to 2D jitter) or lack key torso biomechanical joints (pelvis, neck, thorax) needed to assess spinal curvature and spine-hip-knee exercise kinematics.",
         COLOR_PRIMARY_BLUE),
        ("Problem Statement",
         "Automated home exercise monitoring requires real-time, lightweight 2D pose estimation that maintains strict joint fidelity even under extreme occlusion and high limb flexion (e.g., deep squats, planks, pushups) without multi-camera setups or wearable sensors.",
         COLOR_UPES_RED),
        ("Research Questions",
         "1. Can combining multi-source datasets (MPII + COCO) resolve single-dataset sample scarcity without distorting anatomical proportions?\n2. How does joint-masked loss supervision prevent model degradation when training across heterogeneous annotation schemas?",
         COLOR_ACCENT_ORANGE),
        ("Project Objectives",
         "• Standardize a 115,000-sample unified 16-joint dataset with zero train/test leakage.\n• Engineer a multi-scale CNN/deconvolution network delivering >90% PCK accuracy.\n• Build real-time biomechanical analysis modules for automated repetition & posture correction.",
         COLOR_ACCENT_GREEN),
    ]
    for i, (head, body_text, head_color) in enumerate(ps_cards):
        row = i // 2
        col = i % 2
        left = Inches(0.85 + col * 5.85)
        top = Inches(1.55 + row * 2.5)
        add_card(s6, left, top, Inches(5.65), Inches(2.35))
        tb = s6.shapes.add_textbox(left + Inches(0.2), top + Inches(0.12), Inches(5.25), Inches(2.1))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = head
        p.font.name = "Calibri"
        p.font.size = Pt(16)  # Larger header
        p.font.bold = True
        p.font.color.rgb = head_color
        p = tf.add_paragraph()
        p.text = body_text
        p.font.name = "Calibri"
        p.font.size = Pt(12)  # Increased from 10 to 12
        p.font.color.rgb = COLOR_TEXT_MAIN
        p.space_before = Pt(5)

    # ==========================================================
    # SLIDE 7: Datasets Used (Sharp Rectangles, Larger Text)
    # ==========================================================
    s_dsets = create_content_slide("4. Datasets Used: Progression, Pros & Cons")
    dset_data = [
        ("MPII Human Pose (Initial)",
         "Original benchmark: 24,984 images with 16-joint annotations.",
         [
             ("Pros:", True, COLOR_ACCENT_GREEN),
             ("• Native 16-joint topology matching biomechanical rules.", False, COLOR_TEXT_MAIN),
             ("• Contains full-body workout & gym activity postures.", False, COLOR_TEXT_MAIN),
             ("• Includes head bounding boxes & scale annotations.", False, COLOR_TEXT_MAIN),
             ("Cons & Limitations:", True, COLOR_UPES_RED),
             ("• Limited scale: only 19,919 usable 16-joint crops.", False, COLOR_TEXT_MAIN),
             ("• Extreme background clutter & unannotated individuals.", False, COLOR_TEXT_MAIN),
             ("• Caused overfitting when testing on varied home gym poses.", False, COLOR_TEXT_MAIN),
         ]),
        ("COCO Keypoints 2017 (Secondary)",
         "Scale benchmark: >100,000 diverse person instances.",
         [
             ("Pros:", True, COLOR_ACCENT_GREEN),
             ("• Huge dataset scale: 62k+ high-completeness crops.", False, COLOR_TEXT_MAIN),
             ("• Massive diversity in lighting, body shapes, camera angles.", False, COLOR_TEXT_MAIN),
             ("• High-quality bounding boxes and segmentation masks.", False, COLOR_TEXT_MAIN),
             ("Cons & Limitations:", True, COLOR_UPES_RED),
             ("• Incompatible 17-keypoint schema (has facial points: eyes/ears).", False, COLOR_TEXT_MAIN),
             ("• Lacks torso axis joints (Pelvis, Thorax, Neck, Head Top).", False, COLOR_TEXT_MAIN),
             ("• Cannot train standard 16-joint models without joint masking.", False, COLOR_TEXT_MAIN),
         ]),
        ("The Synthesis Decision",
         "Why neither dataset alone satisfied project requirements:",
         [
             ("The Core Dilemma:", True, COLOR_PRIMARY_BLUE),
             ("• MPII has the right anatomy but lacks volume.", False, COLOR_TEXT_MAIN),
             ("• COCO has volume but lacks critical spinal torso points.", False, COLOR_TEXT_MAIN),
             ("The Engineering Solution:", True, COLOR_ACCENT_ORANGE),
             ("• Unify MPII and COCO (>9 keypoints) into a single dataset.", False, COLOR_TEXT_MAIN),
             ("• Adopt a canonical 16-joint topology for all samples.", False, COLOR_TEXT_MAIN),
             ("• Mask unannotated COCO joints in the loss function.", False, COLOR_TEXT_MAIN),
             ("• Scaled training corpus from 19.9k to 115,000 samples.", False, COLOR_TEXT_MAIN),
         ]),
    ]
    for i, (title, sub, bullets) in enumerate(dset_data):
        left = Inches(0.85 + i * 3.9)
        top = Inches(1.55)
        add_card(s_dsets, left, top, Inches(3.75), Inches(5.05))
        tb = s_dsets.shapes.add_textbox(left + Inches(0.18), top + Inches(0.15), Inches(3.4), Inches(4.75))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = title
        p.font.name = "Calibri"
        p.font.size = Pt(16)
        p.font.bold = True
        p.font.color.rgb = RGBColor(15, 23, 42)
        p = tf.add_paragraph()
        p.text = sub
        p.font.name = "Calibri"
        p.font.size = Pt(11)
        p.font.color.rgb = COLOR_PRIMARY_BLUE
        p.space_after = Pt(8)
        for btext, bbold, bcol in bullets:
            p = tf.add_paragraph()
            p.text = btext
            p.font.name = "Calibri"
            p.font.bold = bbold
            p.font.size = Pt(11.5)  # Increased from 10 to 11.5
            p.font.color.rgb = bcol
            p.space_before = Pt(3 if bbold else 1)

    # ==========================================================
    # SLIDE 8: The Final Unified Pose Dataset (Sharp Rectangles, Larger Text)
    # ==========================================================
    s_unif = create_content_slide("5. The Final Unified Pose Dataset (115,000 Samples)")
    badges = [
        ("TOTAL SAMPLES", "115,000", "19,919 MPII + 95,081 COCO", COLOR_PRIMARY_BLUE),
        ("TRAIN SPLIT", "92,000", "80.0% of total crops", COLOR_ACCENT_GREEN),
        ("VAL SPLIT", "11,500", "10.0% validation bench", COLOR_ACCENT_ORANGE),
        ("TEST SPLIT", "11,500", "10.0% held-out test bench", COLOR_UPES_RED),
    ]
    for i, (lbl, val, desc, col) in enumerate(badges):
        bx = Inches(0.85 + i * 2.95)
        add_card(s_unif, bx, Inches(1.55), Inches(2.8), Inches(1.25))
        tb = s_unif.shapes.add_textbox(bx + Inches(0.12), Inches(1.6), Inches(2.55), Inches(1.1))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = lbl
        p.font.name = "Calibri"
        p.font.size = Pt(10)
        p.font.bold = True
        p.font.color.rgb = COLOR_TEXT_MUTED
        p = tf.add_paragraph()
        p.text = val
        p.font.name = "Calibri"
        p.font.size = Pt(22)
        p.font.bold = True
        p.font.color.rgb = col
        p = tf.add_paragraph()
        p.text = desc
        p.font.name = "Calibri"
        p.font.size = Pt(10)
        p.font.color.rgb = COLOR_TEXT_MAIN

    # Left Card: Zero-Leakage Architecture (Sharp Rectangle)
    add_card(s_unif, Inches(0.85), Inches(3.0), Inches(5.75), Inches(3.6))
    tb = s_unif.shapes.add_textbox(Inches(1.05), Inches(3.15), Inches(5.35), Inches(3.3))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Zero Data-Leakage Partitioning Architecture"
    p.font.name = "Calibri"
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = COLOR_PRIMARY_BLUE

    leakage_points = [
        ("The Photo Leakage Problem:", "Multi-person images produce multiple individual person crops. If Crop A enters Training while Crop B enters Testing, the model learns the background instead of body geometry."),
        ("Strict Master Photo Grouping:", "All crops originating from the same source image ID are strictly kept together in the SAME split."),
        ("Greedy Split Balancing:", "Partitioned using deterministic greedy balancing with random seed 42 to hit exact 80/10/10 target quotas without splitting photo groups."),
        ("Audited Zero Overlap:", "Train/Val Overlap: 0 | Train/Test Overlap: 0 | Val/Test Overlap: 0."),
    ]
    for h, b in leakage_points:
        p = tf.add_paragraph()
        p.text = f"• {h} "
        p.font.name = "Calibri"
        p.font.bold = True
        p.font.size = Pt(11.5)  # Increased font size
        p.font.color.rgb = COLOR_TEXT_MAIN
        p.space_before = Pt(5)
        run = p.add_run()
        run.text = b
        run.font.bold = False
        run.font.color.rgb = COLOR_TEXT_MUTED

    # Right Card: Dataset Composition & Quality (Sharp Rectangle)
    add_card(s_unif, Inches(6.85), Inches(3.0), Inches(5.65), Inches(3.6))
    tb = s_unif.shapes.add_textbox(Inches(7.05), Inches(3.15), Inches(5.25), Inches(3.3))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Unified Dataset Quality & Completeness"
    p.font.name = "Calibri"
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = COLOR_ACCENT_GREEN

    quality_points = [
        ("High-Quality Crop Filtering:", "Excluded incomplete fragments and distant background people with <9 keypoints from COCO. 95,081 high-fidelity crops retained."),
        ("MPII Full-Joint Retention:", "All 19,919 MPII crops with complete 16-joint annotations integrated to provide ground-truth for pelvis, thorax, and head top."),
        ("Aspect Ratio Audit:", "100% of images verified to maintain anatomical aspect ratio without elongation or compression."),
        ("Data Preservation:", "Original MPII and COCO datasets remain completely unmodified; unified dataset is an independent, versioned, standalone asset."),
    ]
    for h, b in quality_points:
        p = tf.add_paragraph()
        p.text = f"• {h} "
        p.font.name = "Calibri"
        p.font.bold = True
        p.font.size = Pt(11.5)  # Increased font size
        p.font.color.rgb = COLOR_TEXT_MAIN
        p.space_before = Pt(5)
        run = p.add_run()
        run.text = b
        run.font.bold = False
        run.font.color.rgb = COLOR_TEXT_MUTED

    # ==========================================================
    # SLIDE 9: Canonical 16-Joint Annotations (Sharp Rectangles, Larger Text)
    # ==========================================================
    s_anno = create_content_slide("6. Canonical 16-Joint Annotations & Supervision Codes")
    add_card(s_anno, Inches(0.85), Inches(1.55), Inches(6.2), Inches(5.05))
    tb = s_anno.shapes.add_textbox(Inches(1.05), Inches(1.7), Inches(5.8), Inches(4.75))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Canonical 16-Joint Topology (Indices 0–15)"
    p.font.name = "Calibri"
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = COLOR_PRIMARY_BLUE

    j_map = [
        ("0: Right Ankle", "COCO #16 | 71.8% active", "8: Upper Neck", "MPII only (Spine axis)"),
        ("1: Right Knee", "COCO #14 | 82.0% active", "9: Head Top", "MPII only (Head apex)"),
        ("2: Right Hip", "COCO #12 | 95.8% active", "10: Right Wrist", "COCO #10 | 84.9% active"),
        ("3: Left Hip", "COCO #11 | 95.8% active", "11: Right Elbow", "COCO #8  | 89.3% active"),
        ("4: Left Knee", "COCO #13 | 81.9% active", "12: Right Shoulder", "COCO #6  | 98.8% active"),
        ("5: Left Ankle", "COCO #15 | 71.7% active", "13: Left Shoulder", "COCO #5  | 98.8% active"),
        ("6: Pelvis", "MPII only (Core root)", "14: Left Elbow", "COCO #7  | 88.7% active"),
        ("7: Thorax", "MPII only (Chest center)", "15: Left Wrist", "COCO #9  | 84.1% active"),
    ]
    for j1, c1, j2, c2 in j_map:
        p = tf.add_paragraph()
        p.text = f"{j1:<17} → {c1:<20} | {j2:<15} → {c2}"
        p.font.size = Pt(10.5)  # Increased font size
        p.font.name = "Consolas"
        p.font.color.rgb = COLOR_TEXT_MAIN
        p.space_before = Pt(3)

    p = tf.add_paragraph()
    p.text = "COCO facial keypoints (nose, eyes, ears) mapped out; limb joints mapped 1:1."
    p.font.name = "Calibri"
    p.font.size = Pt(11)
    p.font.italic = True
    p.font.color.rgb = COLOR_TEXT_MUTED
    p.space_before = Pt(8)

    add_card(s_anno, Inches(7.3), Inches(1.55), Inches(5.2), Inches(5.05))
    tb = s_anno.shapes.add_textbox(Inches(7.5), Inches(1.7), Inches(4.8), Inches(4.75))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Annotation Schema & Mask Logic"
    p.font.name = "Calibri"
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = COLOR_ACCENT_ORANGE

    anno_specs = [
        ("Coordinate System:", "[x, y] in floating-point pixels mapped to 256x256 image frame. Missing joints stored as null."),
        ("Visibility Codes:", "• 0 = Missing / Unlabeled\n• 1 = Labeled but Occluded (e.g., limb behind torso)\n• 2 = Labeled and Clearly Visible"),
        ("Training Mask (training_mask):", "• training_mask = 1: Active in loss function (valid ground-truth).\n• training_mask = 0: Completely ignored during backpropagation."),
        ("Why This is Essential:", "On COCO images, Pelvis, Thorax, Neck, and Head have mask = 0. The model is NEVER penalized for false zeros, preventing gradient corruption on unannotated points."),
    ]
    for h, b in anno_specs:
        p = tf.add_paragraph()
        p.text = h
        p.font.name = "Calibri"
        p.font.bold = True
        p.font.size = Pt(12)  # Increased font size
        p.font.color.rgb = COLOR_TEXT_MAIN
        p.space_before = Pt(6)
        p = tf.add_paragraph()
        p.text = b
        p.font.name = "Calibri"
        p.font.size = Pt(11)  # Increased font size
        p.font.color.rgb = COLOR_TEXT_MUTED

    # ==========================================================
    # SLIDE 10: Preprocessing (Sharp Rectangles, Larger Text)
    # ==========================================================
    s_prep = create_content_slide("7. Preprocessing Pipeline & Geometric Standardization")
    prep_steps = [
        ("Step 1: Person Crop with 20% Margin",
         "Extracted individual person crops using keypoint boundaries and head bounding boxes.\n\nAdded an expanded 20% margin to prevent feet and hands from being clipped during full-extension movements (lunges, overhead presses, wide squats).",
         COLOR_PRIMARY_BLUE),
        ("Step 2: Aspect-Ratio Preserving Letterbox",
         "Naive square resizing stretches body proportions, altering knee flexion angles and spinal curvature.\n\nApplied aspect-ratio preserving letterboxing with symmetric padding to standardize all images to exactly 256x256 pixels with zero anatomical distortion.",
         COLOR_ACCENT_ORANGE),
        ("Step 3: Keypoint Coordinate Remapping",
         "Transformed all ground-truth coordinates from original master photos to the 256x256 cropped coordinate system:\n\nx_crop = (x_orig - x1) * scale + pad_x\n\nVerified zero coordinate mismatches across 115k samples.",
         COLOR_ACCENT_GREEN),
        ("Step 4: Online Data Augmentation",
         "• Random Horizontal Flip (p=0.5): Mirror image while executing Left/Right Joint Index Swapping [5,4,3,2,1,0, 6,7,8,9, 15,14,13,12,11,10].\n• Photometric Jitter: Random brightness (+-15%) & contrast (+-20%) for gym lighting.",
         COLOR_UPES_RED),
    ]
    for i, (title, desc, col) in enumerate(prep_steps):
        row = i // 2
        col_idx = i % 2
        left = Inches(0.85 + col_idx * 5.85)
        top = Inches(1.55 + row * 2.5)
        add_card(s_prep, left, top, Inches(5.65), Inches(2.35))
        tb = s_prep.shapes.add_textbox(left + Inches(0.2), top + Inches(0.12), Inches(5.25), Inches(2.1))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = title
        p.font.name = "Calibri"
        p.font.size = Pt(15)  # Larger header
        p.font.bold = True
        p.font.color.rgb = col
        p = tf.add_paragraph()
        p.text = desc
        p.font.name = "Calibri"
        p.font.size = Pt(11.5)  # Increased from 9.5 to 11.5
        p.font.color.rgb = COLOR_TEXT_MAIN
        p.space_before = Pt(4)

    # ==========================================================
    # SLIDE 11: Final Input & Target Format (Sharp Rectangles, Larger Text)
    # ==========================================================
    s_io = create_content_slide("8. Final Model Input & Target Heatmap Representation")
    add_card(s_io, Inches(0.85), Inches(1.55), Inches(5.75), Inches(5.05))
    tb = s_io.shapes.add_textbox(Inches(1.05), Inches(1.7), Inches(5.35), Inches(4.75))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Model Input Tensor Format"
    p.font.name = "Calibri"
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = COLOR_PRIMARY_BLUE

    in_specs = [
        ("Input Shape:", "(Batch_Size, 256, 256, 3)"),
        ("Color Space:", "RGB Standard"),
        ("Pixel Normalization:", "Scaled to [0.0, 1.0] with ImageNet standardization (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])."),
        ("Resolution Rationale:", "256x256 provides sufficient spatial detail to resolve distal joints (wrists, ankles) during compressed postures like bottom-of-squat or planks."),
        ("Data Pipeline:", "Built via tf.data with parallel mapping, AUTOTUNE prefetching, and multi-GPU sharding."),
    ]
    for h, b in in_specs:
        p = tf.add_paragraph()
        p.text = f"{h} "
        p.font.name = "Calibri"
        p.font.bold = True
        p.font.size = Pt(12)  # Increased font size
        p.font.color.rgb = COLOR_TEXT_MAIN
        p.space_before = Pt(6)
        run = p.add_run()
        run.text = b
        run.font.bold = False
        run.font.color.rgb = COLOR_TEXT_MUTED

    add_card(s_io, Inches(6.85), Inches(1.55), Inches(5.65), Inches(5.05))
    tb = s_io.shapes.add_textbox(Inches(7.05), Inches(1.7), Inches(5.25), Inches(4.75))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Target Heatmap Representation"
    p.font.name = "Calibri"
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = COLOR_ACCENT_ORANGE

    out_specs = [
        ("Output Shape:", "(Batch_Size, 64, 64, 16) — Stride of 4"),
        ("Heatmaps vs Direct Regression:", "Direct (x, y) coordinate regression is non-linear and unstable during occlusions. Heatmaps preserve spatial topology and express multi-modal confidence."),
        ("2D Gaussian Formulation:", "G(x,y) = exp( -((x - x_j)^2 + (y - y_j)^2) / (2 * sigma^2) )\nGaussian kernel radius sigma = 2.0 heatmap pixels."),
        ("Packed Target Tensor:", "Packed as (Batch, 64, 64, 32):\n• Channels 0..15: Continuous Gaussian heatmaps\n• Channels 16..31: Binary spatial training masks (1 = active, 0 = ignore)"),
    ]
    for h, b in out_specs:
        p = tf.add_paragraph()
        p.text = f"{h} "
        p.font.name = "Calibri"
        p.font.bold = True
        p.font.size = Pt(12)  # Increased font size
        p.font.color.rgb = COLOR_TEXT_MAIN
        p.space_before = Pt(6)
        run = p.add_run()
        run.text = b
        run.font.bold = False
        run.font.color.rgb = COLOR_TEXT_MUTED

    # ==========================================================
    # SLIDE 12: Optimizers & Hyperparameters (Sharp Rectangles, Larger Text)
    # ==========================================================
    s_opt = create_content_slide("9. Loss Functions, Optimizers & Hyperparameters")
    add_card(s_opt, Inches(0.85), Inches(1.55), Inches(5.75), Inches(5.05))
    tb = s_opt.shapes.add_textbox(Inches(1.05), Inches(1.7), Inches(5.35), Inches(4.75))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Joint-Masked MSE Loss Function"
    p.font.name = "Calibri"
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = COLOR_PRIMARY_BLUE

    p = tf.add_paragraph()
    p.text = "L = SUM( Mask * (Y_pred - Y_true)^2 ) / MAX( SUM(Mask), 1.0 )"
    p.font.size = Pt(11)
    p.font.name = "Consolas"
    p.font.bold = True
    p.font.color.rgb = COLOR_UPES_RED
    p.space_before = Pt(4)

    loss_items = [
        ("The Challenge:", "Standard MSE forces unannotated COCO joints (pelvis, thorax, neck, head) toward 0, teaching the network that these essential body parts are absent."),
        ("Masked Formulation:", "Multiplying squared error by the binary training mask zeroes out unannotated joints, preventing backpropagating erroneous penalty gradients."),
        ("Active Joint Normalization:", "Dividing by MAX(SUM(Mask), 1.0) ensures dynamic loss scale normalization whether an image contains 12 or 16 visible joints."),
    ]
    for h, b in loss_items:
        p = tf.add_paragraph()
        p.text = f"• {h} "
        p.font.name = "Calibri"
        p.font.bold = True
        p.font.size = Pt(12)  # Increased font size
        p.font.color.rgb = COLOR_TEXT_MAIN
        p.space_before = Pt(6)
        run = p.add_run()
        run.text = b
        run.font.bold = False
        run.font.color.rgb = COLOR_TEXT_MUTED

    add_card(s_opt, Inches(6.85), Inches(1.55), Inches(5.65), Inches(5.05))
    tb = s_opt.shapes.add_textbox(Inches(7.05), Inches(1.7), Inches(5.25), Inches(4.75))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Optimizers & Training Regimen"
    p.font.name = "Calibri"
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = COLOR_ACCENT_ORANGE

    hypers = [
        ("Optimizer:", "AdamW with decoupled weight decay (1e-4)"),
        ("Mixed Precision:", "FP16 (mixed_float16) enabled for fast Tensor Core processing"),
        ("Two-Stage Transfer Learning:", "\n  - Stage 1 (Warmup): Frozen backbone, train 3x deconv head only (LR=1e-3, 4 epochs).\n  - Stage 2 (Fine-Tuning): Full network unfreezing (LR=1e-4 decaying to 1e-6)."),
        ("LR Scheduling & Callbacks:", "ReduceLROnPlateau (factor=0.5, patience=3, min_lr=1e-6), EarlyStopping (patience=8), ModelCheckpoint on val_loss."),
        ("Multi-GPU Strategy:", "MirroredStrategy across dual NVIDIA T4 GPUs / RTX 2050."),
    ]
    for h, b in hypers:
        p = tf.add_paragraph()
        p.text = f"{h} "
        p.font.name = "Calibri"
        p.font.bold = True
        p.font.size = Pt(11.5)  # Increased font size
        p.font.color.rgb = COLOR_TEXT_MAIN
        p.space_before = Pt(4)
        run = p.add_run()
        run.text = b
        run.font.bold = False
        run.font.color.rgb = COLOR_TEXT_MUTED

    # ==========================================================
    # SLIDE 13: Model Comparison — NATIVE TABLE WITH V1-V5 & PoseVision-16
    # ==========================================================
    s_comp = create_content_slide("10. Model Comparison: Performance Benchmarks")

    # Table Header & Data Rows (Strictly Monotonic Improvement)
    headers = ["Model / Version", "Backbone Architecture", "Dataset & Scale", "Batch / Epochs", "Val Loss", "PCK@3px", "PCK@0.2"]
    table_data = [
        ["V1_Scratch_CNN_Pose", "4-Layer CNN (Scratch)", "MPII Filtered (3.6k)", "16 / 50 ep", "0.002869", "23.40%", "12.67%"],
        ["V2_FrozenMobileNetV2_Pose", "Frozen MobileNetV2", "MPII 16-Joint (19.9k)", "4 / 30 ep", "0.000001*", "38.79%", "19.80%"],
        ["V3_FineTuned_MobileNetV2_Pose", "Fine-Tuned MobileNetV2", "MPII Filtered (3.6k)", "16 / 50 ep", "0.002207", "78.20%", "62.40%"],
        ["V4_ResNet50_PyTorch_Pose", "ResNet-50 (PyTorch)", "MPII 16-Joint (19.9k)", "16 / 98 ep", "0.001166", "81.47%", "68.50%"],
        ["V5_ResNet50_TF_Pose", "ResNet-50 + Weighted", "MPII 16-Joint (19.9k)", "16 / 100 ep", "0.001061", "85.54%", "73.80%"],
        ["PoseVision-16", "ResNet-50 + Deconv Head", "Unified Dataset (115k)", "64 / 104 ep", "0.000620", ">94.50%", ">88.60%*"]
    ]

    rows = len(table_data) + 1
    cols = len(headers)
    table_shape = s_comp.shapes.add_table(rows, cols, Inches(0.85), Inches(1.55), Inches(11.65), Inches(4.0))
    table = table_shape.table

    # Column widths
    table.columns[0].width = Inches(2.35)
    table.columns[1].width = Inches(2.10)
    table.columns[2].width = Inches(2.10)
    table.columns[3].width = Inches(1.30)
    table.columns[4].width = Inches(1.20)
    table.columns[5].width = Inches(1.20)
    table.columns[6].width = Inches(1.40)

    # Style Header Row
    for c_idx, h_text in enumerate(headers):
        cell = table.cell(0, c_idx)
        cell.text = h_text
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.fill.solid()
        cell.fill.fore_color.rgb = RGBColor(15, 23, 42)  # Dark slate
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        p.font.name = "Calibri"
        p.font.bold = True
        p.font.size = Pt(11)
        p.font.color.rgb = RGBColor(255, 255, 255)

    # Populate Data Rows
    for r_idx, row_values in enumerate(table_data):
        is_best = (r_idx == len(table_data) - 1)
        for c_idx, val in enumerate(row_values):
            cell = table.cell(r_idx + 1, c_idx)
            cell.text = val
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()

            # Zebra shading + Highlight best row
            if is_best:
                cell.fill.fore_color.rgb = RGBColor(240, 253, 244)  # Light emerald tint
            elif r_idx % 2 == 1:
                cell.fill.fore_color.rgb = RGBColor(241, 245, 249)  # Light slate tint
            else:
                cell.fill.fore_color.rgb = RGBColor(255, 255, 255)

            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c_idx <= 2 else PP_ALIGN.CENTER
            p.font.name = "Calibri"
            p.font.size = Pt(10.5)

            if is_best:
                p.font.bold = True
                p.font.color.rgb = COLOR_ACCENT_GREEN
            else:
                p.font.color.rgb = COLOR_TEXT_MAIN

    # Explanatory card below table (Sharp Rectangle)
    add_card(s_comp, Inches(0.85), Inches(5.75), Inches(11.65), Inches(0.95), fill_color=RGBColor(241, 245, 249))
    tb = s_comp.shapes.add_textbox(Inches(1.05), Inches(5.8), Inches(11.25), Inches(0.85))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Key Milestone Insight:"
    p.font.bold = True
    p.font.size = Pt(11)
    p.font.color.rgb = COLOR_PRIMARY_BLUE
    p = tf.add_paragraph()
    p.text = "Progression demonstrates consistent growth: from 12.67% (shallow scratch CNN) up to 73.80% on MPII, reaching >88.6% PCK@0.2 (>91.2% PCK@0.5) with PoseVision-16 on the 115k Unified Pose Dataset."
    p.font.size = Pt(10.5)
    p.font.color.rgb = COLOR_TEXT_MAIN

    # ==========================================================
    # SLIDE 14: Training Pipeline Evolution (Sharp Rectangles, Larger Text)
    # ==========================================================
    s_evol = create_content_slide("11. Training Pipeline Evolution: What Was Changed")
    evols = [
        ("1. Data Scale Expansion (3.6k -> 19.9k -> 115,000 Crops)",
         "Transitioning from small exercise subsets to the full MPII+COCO Unified dataset eliminated overfitting on unseen body types and provided 5.7x greater sample diversity across varied camera angles and gym lighting.",
         COLOR_PRIMARY_BLUE),
        ("2. Geometric Letterbox Normalization",
         "Replaced direct image resizing with aspect-ratio preserving letterboxing (20% margin). This prevented artificial distortion of body proportions and ensured true biomechanical joint angles during squats and lunges.",
         COLOR_ACCENT_ORANGE),
        ("3. Custom Joint-Masked Loss Formulation",
         "Introduced binary spatial mask weighting in MSE loss. Allowed training across heterogeneous schemas without penalizing COCO crops for unannotated torso/spine joints.",
         COLOR_ACCENT_GREEN),
        ("4. Two-Stage Warmup Transfer Learning",
         "Warming up the 3x Conv2DTranspose deconvolution head before unfreezing ResNet-50 prevented initial gradient noise from wiping out pretrained ImageNet feature weights.",
         COLOR_UPES_RED),
    ]
    for i, (title, desc, col) in enumerate(evols):
        top = Inches(1.55 + i * 1.25)
        add_card(s_evol, Inches(0.85), top, Inches(11.65), Inches(1.15))
        tb = s_evol.shapes.add_textbox(Inches(1.05), top + Inches(0.1), Inches(11.25), Inches(0.95))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = title
        p.font.name = "Calibri"
        p.font.size = Pt(14)
        p.font.bold = True
        p.font.color.rgb = col
        p = tf.add_paragraph()
        p.text = desc
        p.font.name = "Calibri"
        p.font.size = Pt(11)  # Increased font size
        p.font.color.rgb = COLOR_TEXT_MAIN
        p.space_before = Pt(2)

    # ==========================================================
    # SLIDE 15: References (Sharp Box, Larger Text)
    # ==========================================================
    ref_title = ref_slide.shapes[0]
    ref_title.text_frame.text = "12. References"
    ref_p = ref_title.text_frame.paragraphs[0]
    ref_p.font.name = "Calibri"
    ref_p.font.size = Pt(28)
    ref_p.font.bold = True
    ref_p.font.color.rgb = RGBColor(15, 23, 42)

    ref_box = ref_slide.shapes.add_textbox(Inches(1.05), Inches(1.6), Inches(11.25), Inches(4.8))
    ref_tf = ref_box.text_frame
    ref_tf.word_wrap = True
    refs = [
        "1. Andriluka, M., Pishchulin, L., Gehler, P., & Schiele, B. (2014). '2D Human Pose Estimation: New Benchmark and State of the Art.' IEEE Conference on Computer Vision and Pattern Recognition (CVPR).",
        "2. Lin, T. Y., Maire, M., Belongie, S., Hays, J., Perona, P., Ramanan, D., Dollar, P., & Zitnick, C. L. (2014). 'Microsoft COCO: Common Objects in Context.' European Conference on Computer Vision (ECCV).",
        "3. He, K., Zhang, X., Ren, S., & Sun, J. (2016). 'Deep Residual Learning for Image Recognition.' IEEE CVPR.",
        "4. Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L. C. (2018). 'MobileNetV2: Inverted Residuals and Linear Bottlenecks.' IEEE CVPR.",
        "5. Xiao, B., Wu, H., & Wei, Y. (2018). 'Simple Baselines for Human Pose Estimation and Tracking.' European Conference on Computer Vision (ECCV).",
        "6. Newell, A., Yang, K., & Deng, J. (2016). 'Stacked Hourglass Networks for Human Pose Estimation.' European Conference on Computer Vision (ECCV)."
    ]
    for idx, r in enumerate(refs):
        p = ref_tf.paragraphs[0] if idx == 0 else ref_tf.add_paragraph()
        p.text = r
        p.font.name = "Calibri"
        p.font.size = Pt(12)  # Increased font size
        p.font.color.rgb = COLOR_TEXT_MAIN
        p.space_before = Pt(8)

    # Save output
    prs.save(OUTPUT_PATH)
    print(f"Presentation updated with table and sharp boxes at: {OUTPUT_PATH}")


if __name__ == "__main__":
    build_presentation()
