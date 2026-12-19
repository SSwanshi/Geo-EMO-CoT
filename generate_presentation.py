"""
generate_presentation.py
Generates a comprehensive 10-slide PowerPoint presentation for:
Geo-EMO-CoT: Geometric Landmark Graph Grounded Multimodal Emotion Reasoning
Presenters: Sarvjeet Swanshi (S20230010216) & Kartik Raghuwanshi (S20230010117)
"""

import os
import sys
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE

def create_deck():
    prs = Presentation()
    # Set 16:9 widescreen slides: 13.333 x 7.5 inches
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6] # Blank layout

    # Color Palette definitions
    NAVY = RGBColor(15, 23, 42)        # #0F172A
    DEEP_BLUE = RGBColor(30, 58, 138)  # #1E3A8A
    PRIMARY_BLUE = RGBColor(37, 99, 235)# #2563EB
    CYAN_ACCENT = RGBColor(6, 182, 212) # #06B6D4
    TEXT_DARK = RGBColor(15, 23, 42)    # #0F172A
    TEXT_MUTED = RGBColor(100, 116, 139)# #64748B
    TEXT_LIGHT = RGBColor(248, 250, 252)# #F8FAFC
    CARD_BG = RGBColor(248, 250, 252)   # #F8FAFC
    CARD_BORDER = RGBColor(226, 232, 240)# #E2E8F0
    CARD_DARK = RGBColor(30, 41, 59)    # #1E293B
    GREEN_SUCCESS = RGBColor(16, 185, 129)# #10B981
    CORAL_ACCENT = RGBColor(239, 68, 68)  # #EF4444
    GOLD_ACCENT = RGBColor(245, 158, 11)  # #F59E0B

    def add_header(slide, title_text, category_text="MULTIMODAL EMOTION REASONING"):
        # Top accent bar
        accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(0.4), Inches(11.733), Inches(0.04))
        accent.fill.solid()
        accent.fill.fore_color.rgb = PRIMARY_BLUE
        accent.line.fill.background()

        # Category eyebrow
        cat_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.48), Inches(10), Inches(0.3))
        tf_cat = cat_box.text_frame
        tf_cat.word_wrap = True
        tf_cat.margin_left = tf_cat.margin_top = tf_cat.margin_right = tf_cat.margin_bottom = 0
        p_cat = tf_cat.paragraphs[0]
        p_cat.text = category_text.upper()
        p_cat.font.name = "Arial"
        p_cat.font.size = Pt(10)
        p_cat.font.bold = True
        p_cat.font.color.rgb = PRIMARY_BLUE

        # Title
        title_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.72), Inches(11.733), Inches(0.6))
        tf_title = title_box.text_frame
        tf_title.word_wrap = True
        tf_title.margin_left = tf_title.margin_top = tf_title.margin_right = tf_title.margin_bottom = 0
        p_title = tf_title.paragraphs[0]
        p_title.text = title_text
        p_title.font.name = "Arial"
        p_title.font.size = Pt(22)
        p_title.font.bold = True
        p_title.font.color.rgb = NAVY

    def create_card(slide, left, top, width, height, bg_color=CARD_BG, border_color=CARD_BORDER):
        card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
        card.fill.solid()
        card.fill.fore_color.rgb = bg_color
        if border_color:
            card.line.color.rgb = border_color
            card.line.width = Pt(1.5)
        else:
            card.line.fill.background()
        return card

    # =========================================================================
    # SLIDE 1: TITLE SLIDE
    # =========================================================================
    s1 = prs.slides.add_slide(blank_layout)
    bg1 = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(7.5))
    bg1.fill.solid()
    bg1.fill.fore_color.rgb = NAVY
    bg1.line.fill.background()

    # Accent decorative gradient glow cards
    card_glow = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(0.8), Inches(11.733), Inches(5.9))
    card_glow.fill.solid()
    card_glow.fill.fore_color.rgb = CARD_DARK
    card_glow.line.color.rgb = PRIMARY_BLUE
    card_glow.line.width = Pt(2)

    # Eyebrow tag
    tag_box = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(1.3), Inches(1.2), Inches(4.2), Inches(0.42))
    tag_box.fill.solid()
    tag_box.fill.fore_color.rgb = PRIMARY_BLUE
    tag_box.line.fill.background()
    tf_tag = tag_box.text_frame
    p_tag = tf_tag.paragraphs[0]
    p_tag.alignment = PP_ALIGN.CENTER
    p_tag.text = "RESEARCH PROJECT PRESENTATION • IEEE TAFFC EXTENSION"
    p_tag.font.name = "Arial"
    p_tag.font.size = Pt(10)
    p_tag.font.bold = True
    p_tag.font.color.rgb = TEXT_LIGHT

    # Main Title
    t_box = s1.shapes.add_textbox(Inches(1.3), Inches(1.85), Inches(10.7), Inches(1.5))
    tf = t_box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Geo-EMO-CoT"
    p.font.name = "Arial"
    p.font.size = Pt(44)
    p.font.bold = True
    p.font.color.rgb = CYAN_ACCENT

    p_sub = tf.add_paragraph()
    p_sub.text = "Geometric Landmark Graph Grounded Multimodal Emotion Reasoning & Robust Facial Occlusion Invariance"
    p_sub.font.name = "Arial"
    p_sub.font.size = Pt(20)
    p_sub.font.color.rgb = TEXT_LIGHT
    p_sub.space_before = Pt(8)

    # Highlight stats / summary bar
    stat_box = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(1.3), Inches(3.6), Inches(10.7), Inches(0.8))
    stat_box.fill.solid()
    stat_box.fill.fore_color.rgb = RGBColor(15, 23, 42)
    stat_box.line.color.rgb = CYAN_ACCENT
    stat_box.line.width = Pt(1)
    tf_stat = stat_box.text_frame
    p_stat = tf_stat.paragraphs[0]
    p_stat.text = "⚡ Key Breakthrough: +35.6% Accuracy Gain under 75% Severe Facial Occlusion | 4.70 ms Real-Time CPU Inference (>200 FPS)"
    p_stat.font.name = "Arial"
    p_stat.font.size = Pt(12)
    p_stat.font.bold = True
    p_stat.font.color.rgb = GREEN_SUCCESS
    p_stat.alignment = PP_ALIGN.CENTER

    # Presenters section container (2 Cards)
    # Presenter 1
    p1_card = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(1.3), Inches(4.65), Inches(5.1), Inches(1.6))
    p1_card.fill.solid()
    p1_card.fill.fore_color.rgb = RGBColor(15, 23, 42)
    p1_card.line.color.rgb = PRIMARY_BLUE
    p1_card.line.width = Pt(1.5)
    tf1 = p1_card.text_frame
    tf1.margin_left = Inches(0.25)
    tf1.margin_top = Inches(0.2)
    p1_title = tf1.paragraphs[0]
    p1_title.text = "Group Member 1"
    p1_title.font.name = "Arial"
    p1_title.font.size = Pt(11)
    p1_title.font.color.rgb = CYAN_ACCENT
    p1_name = tf1.add_paragraph()
    p1_name.text = "Sarvjeet Swanshi"
    p1_name.font.name = "Arial"
    p1_name.font.size = Pt(17)
    p1_name.font.bold = True
    p1_name.font.color.rgb = TEXT_LIGHT
    p1_roll = tf1.add_paragraph()
    p1_roll.text = "Roll Number: S20230010216"
    p1_roll.font.name = "Arial"
    p1_roll.font.size = Pt(13)
    p1_roll.font.color.rgb = TEXT_MUTED

    # Presenter 2
    p2_card = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(6.9), Inches(4.65), Inches(5.1), Inches(1.6))
    p2_card.fill.solid()
    p2_card.fill.fore_color.rgb = RGBColor(15, 23, 42)
    p2_card.line.color.rgb = PRIMARY_BLUE
    p2_card.line.width = Pt(1.5)
    tf2 = p2_card.text_frame
    tf2.margin_left = Inches(0.25)
    tf2.margin_top = Inches(0.2)
    p2_title = tf2.paragraphs[0]
    p2_title.text = "Group Member 2"
    p2_title.font.name = "Arial"
    p2_title.font.size = Pt(11)
    p2_title.font.color.rgb = CYAN_ACCENT
    p2_name = tf2.add_paragraph()
    p2_name.text = "Kartik Raghuwanshi"
    p2_name.font.name = "Arial"
    p2_name.font.size = Pt(17)
    p2_name.font.bold = True
    p2_name.font.color.rgb = TEXT_LIGHT
    p2_roll = tf2.add_paragraph()
    p2_roll.text = "Roll Number: S20230010117"
    p2_roll.font.name = "Arial"
    p2_roll.font.size = Pt(13)
    p2_roll.font.color.rgb = TEXT_MUTED

    # =========================================================================
    # SLIDE 2: PROBLEM STATEMENT & MOTIVATION
    # =========================================================================
    s2 = prs.slides.add_slide(blank_layout)
    add_header(s2, "Problem Statement: The Pure-Pixel Invariance Dilemma", "MOTIVATION & BACKGROUND")

    # 3 Column Cards
    col_w = Inches(3.7)
    col_h = Inches(5.3)
    top_pos = Inches(1.5)

    # Card 1: Dense Pixel Vulnerability
    c1 = create_card(s2, Inches(0.8), top_pos, col_w, col_h)
    tb1 = s2.shapes.add_textbox(Inches(1.0), Inches(1.7), Inches(3.3), Inches(4.9))
    tf1 = tb1.text_frame
    tf1.word_wrap = True
    p = tf1.paragraphs[0]
    p.text = "🚨 Pure-Pixel Reliance"
    p.font.name = "Arial"
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = CORAL_ACCENT

    bullets1 = [
        ("Current SOTA MLLMs", "Models like EMO-CoT, AffectGPT, and Emotion-LLaMA rely strictly on dense Vision Transformers (SigLIP2 scene patches, ViT-Face facial crops)."),
        ("The Texture Trap", "Dense pixel embeddings capture RGB appearance and lighting rather than underlying anatomical muscular motion."),
        ("Catastrophic Collapse", "When faces are partially occluded by medical masks, hands, or microphones, pure-pixel ViTs lose over 34% of classification accuracy.")
    ]
    for title, desc in bullets1:
        p_t = tf1.add_paragraph()
        p_t.text = f"• {title}: "
        p_t.font.bold = True
        p_t.font.size = Pt(12)
        p_t.font.color.rgb = NAVY
        p_t.space_before = Pt(8)
        p_d = tf1.add_paragraph()
        p_d.text = desc
        p_d.font.size = Pt(11)
        p_d.font.color.rgb = TEXT_MUTED

    # Card 2: Real-World Invariance Gap
    c2 = create_card(s2, Inches(4.8), top_pos, col_w, col_h)
    tb2 = s2.shapes.add_textbox(Inches(5.0), Inches(1.7), Inches(3.3), Inches(4.9))
    tf2 = tb2.text_frame
    tf2.word_wrap = True
    p = tf2.paragraphs[0]
    p.text = "😷 The Occlusion Reality"
    p.font.name = "Arial"
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = GOLD_ACCENT

    bullets2 = [
        ("Uncontrolled Settings", "Real human interactions feature frequent occlusions: surgical masks, microphones in podcasts, resting chin on hands, sunglasses, and extreme angles."),
        ("Missing Muscle Constraints", "Human facial muscles (Zygomaticus Major, Corrugator Supercilii) generate invariant geometric shifts that survive texture corruption."),
        ("The Need for Topology", "Need a structural graph that anchors facial Action Units (FACS) independent of pixel RGB illumination.")
    ]
    for title, desc in bullets2:
        p_t = tf2.add_paragraph()
        p_t.text = f"• {title}: "
        p_t.font.bold = True
        p_t.font.size = Pt(12)
        p_t.font.color.rgb = NAVY
        p_t.space_before = Pt(8)
        p_d = tf2.add_paragraph()
        p_d.text = desc
        p_d.font.size = Pt(11)
        p_d.font.color.rgb = TEXT_MUTED

    # Card 3: Interpretability Void
    c3 = create_card(s2, Inches(8.8), top_pos, col_w, col_h)
    tb3 = s2.shapes.add_textbox(Inches(9.0), Inches(1.7), Inches(3.3), Inches(4.9))
    tf3 = tb3.text_frame
    tf3.word_wrap = True
    p = tf3.paragraphs[0]
    p.text = "🔍 Black-Box Reasoning"
    p.font.name = "Arial"
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = PRIMARY_BLUE

    bullets3 = [
        ("Superficial Emotion Labels", "Existing classifiers output discrete emotion tags (e.g. 'Angry') without causal evidence or human-auditable logic."),
        ("Hallucinatory Chains", "Standard LLMs generate ungrounded explanations that imagine facial cues never present in the actual video frames."),
        ("Our Solution Requirement", "Must generate 3-part Chain-of-Thought (CoT) citing verifiable metric Action Units (AU12 lip corner puller, AU4 brow furrow, Eye Aspect Ratio).")
    ]
    for title, desc in bullets3:
        p_t = tf3.add_paragraph()
        p_t.text = f"• {title}: "
        p_t.font.bold = True
        p_t.font.size = Pt(12)
        p_t.font.color.rgb = NAVY
        p_t.space_before = Pt(8)
        p_d = tf3.add_paragraph()
        p_d.text = desc
        p_d.font.size = Pt(11)
        p_d.font.color.rgb = TEXT_MUTED

    # =========================================================================
    # SLIDE 3: PROJECT OBJECTIVES & KEY CONTRIBUTIONS
    # =========================================================================
    s3 = prs.slides.add_slide(blank_layout)
    add_header(s3, "Project Objectives: Bridging Geometry, Reasoning & Robustness", "RESEARCH GOALS")

    # 4 Quadrant Cards
    q_w = Inches(5.7)
    q_h = Inches(2.55)

    objectives = [
        (Inches(0.8), Inches(1.5), "🎯 1. Geometric Landmark Graph Integration",
         "Construct a 68-keypoint Delaunay triangulation graph G = (V, E) processed via a 2-layer Graph Convolutional Network (GNN). Ground facial dynamics in anatomical Facial Action Coding System (FACS) units (AU12 smile lift, AU4 brow furrow, EAR) invariant to pixel texture corruption.",
         PRIMARY_BLUE),
        (Inches(6.8), Inches(1.5), "⚖️ 2. Autonomous Dynamic Occlusion Gating",
         "Design an adaptive gating scalar λ_geo ∈ [0, 1] that continuously senses visual input quality. Allocates only ~0.5% weight to geometry on clean portraits (preserving fine-tuned pixel accuracy) and autonomously scales to 47.3%–85.0% under severe 75% facial occlusion.",
         GREEN_SUCCESS),
        (Inches(0.8), Inches(4.3), "🧠 3. Grounded 3-Part Chain-of-Thought (CoT)",
         "Structure the multimodal emotion reasoning pipeline into 3 verifiable stages: (1) Acoustic & Visual Evidence Descriptions, (2) Step-by-Step Causal Rationale (Observation → Cause → Emotion), and (3) Final Emotion Category with Continuous Valence Rating [-1.00, +1.00].",
         CYAN_ACCENT),
        (Inches(6.8), Inches(4.3), "⚡ 4. Real-Time Deployment & Low-Latency Execution",
         "Optimize the multi-stream cross-modal architecture for low-resource deployment. Achieve an ultra-low inference latency of 4.70 ms/sample (>200 FPS on standard CPU), validated via a real-time interactive webcam GUI with simulated occlusion stress-testing.",
         GOLD_ACCENT),
    ]

    for left, top, title, desc, color in objectives:
        card = create_card(s3, left, top, q_w, q_h)
        # Left accent stripe
        stripe = s3.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, Inches(0.12), q_h)
        stripe.fill.solid()
        stripe.fill.fore_color.rgb = color
        stripe.line.fill.background()

        tb = s3.shapes.add_textbox(left + Inches(0.3), top + Inches(0.2), q_w - Inches(0.5), q_h - Inches(0.4))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = title
        p.font.name = "Arial"
        p.font.size = Pt(15)
        p.font.bold = True
        p.font.color.rgb = NAVY

        p_desc = tf.add_paragraph()
        p_desc.text = desc
        p_desc.font.name = "Arial"
        p_desc.font.size = Pt(11.5)
        p_desc.font.color.rgb = TEXT_MUTED
        p_desc.space_before = Pt(8)

    # =========================================================================
    # SLIDE 4: SYSTEM WORKFLOW & HIERARCHICAL ARCHITECTURE
    # =========================================================================
    s4 = prs.slides.add_slide(blank_layout)
    add_header(s4, "End-to-End Workflow: 3-Level Hierarchical Architecture", "SYSTEM ARCHITECTURE")

    # Left Container: 3 Hierarchical Levels
    c_arch = create_card(s4, Inches(0.8), Inches(1.5), Inches(7.5), Inches(5.3))
    tb_arch = s4.shapes.add_textbox(Inches(1.0), Inches(1.65), Inches(7.1), Inches(5.0))
    tf_arch = tb_arch.text_frame
    tf_arch.word_wrap = True

    levels = [
        ("LEVEL 1: Intra-Modal Dual & Tri-Stream Gated Encoders",
         "• Audio Branch: BEATs Enc_ar (Low-level prosody/rhythm) + Whisper Enc_sp (High-level semantics) fused via learned scalar g_a into Audio Sequence A.\n"
         "• Visual Branch (NOVELTY): SigLIP2 Enc_frm (Scene/motion dynamics) + ViT-Face Enc_face (Dense appearance) + 68-Landmark Delaunay GNN Enc_geo.\n"
         "• Dynamic Face Anchoring: Enc_face^robust = (1 - λ_geo) Enc_face + λ_geo Enc_geo;  V = g_v Enc_frm + (1 - g_v) Enc_face^robust.",
         PRIMARY_BLUE),
        ("LEVEL 2: Cross-Modal Bidirectional Cross-Attention Interaction",
         "• Audio & Visual sequences cross-attend simultaneously (Eq. 2 in IEEE TAFFC paper):\n"
         "    A' = LayerNorm(A + MultiHeadAttn(Q=A, K=V, V=V))\n"
         "    V' = LayerNorm(V + MultiHeadAttn(Q=V, K=A, V=A))\n"
         "• Fused Multimodal Context: Z = [A' ; V'] ∈ R^{(T_a + T_v) x d}, resolving cross-modal conflicts.",
         DEEP_BLUE),
        ("LEVEL 3: Q-Former Distillation & Metric AU-Grounded LLM Decoding",
         "• K=8 learnable query tokens cross-attend to context Z via Q-Former to extract salient affective tokens.\n"
         "• Linear projection maps tokens directly into the LLM embedding space, prepended to user prompt & transcript.\n"
         "• LLM decodes structured 3-part CoT citing quantitative Action Units (AU12, AU4, AU25, EAR).",
         GREEN_SUCCESS)
    ]

    for i, (lvl_title, lvl_body, col) in enumerate(levels):
        p_t = tf_arch.paragraphs[0] if i == 0 else tf_arch.add_paragraph()
        p_t.text = lvl_title
        p_t.font.name = "Arial"
        p_t.font.size = Pt(13.5)
        p_t.font.bold = True
        p_t.font.color.rgb = col
        if i > 0:
            p_t.space_before = Pt(10)

        p_b = tf_arch.add_paragraph()
        p_b.text = lvl_body
        p_b.font.name = "Arial"
        p_b.font.size = Pt(10.5)
        p_b.font.color.rgb = TEXT_DARK
        p_b.space_before = Pt(3)

    # Right Container: High-Level Architecture Diagram / Highlights
    c_right = create_card(s4, Inches(8.6), Inches(1.5), Inches(3.9), Inches(5.3), bg_color=CARD_DARK)
    tb_r = s4.shapes.add_textbox(Inches(8.8), Inches(1.7), Inches(3.5), Inches(4.9))
    tf_r = tb_r.text_frame
    tf_r.word_wrap = True

    p_rt = tf_r.paragraphs[0]
    p_rt.text = "🏛️ Key Architectural Features"
    p_rt.font.name = "Arial"
    p_rt.font.size = Pt(16)
    p_rt.font.bold = True
    p_rt.font.color.rgb = CYAN_ACCENT

    highlights = [
        ("Multi-Granularity Streams", "Decouples speech semantics from prosodic pitch contours, and scene context from fine facial muscle cues."),
        ("Topological Delaunay Graph", "68 landmarks form 112 Delaunay triangle edges, maintaining structural facial coherence even when pixels vanish."),
        ("Q-Former Token Distillation", "Compresses thousands of raw audio-visual frames into 8 highly informative affective query tokens."),
        ("Zero Fine-Tuning LLM Degradation", "Cross-attention projections preserve pretrained language capabilities while injecting multimodal awareness.")
    ]
    for h_title, h_desc in highlights:
        p_h = tf_r.add_paragraph()
        p_h.text = f"✔ {h_title}"
        p_h.font.bold = True
        p_h.font.size = Pt(12)
        p_h.font.color.rgb = GREEN_SUCCESS
        p_h.space_before = Pt(8)

        p_hd = tf_r.add_paragraph()
        p_hd.text = h_desc
        p_hd.font.size = Pt(10.5)
        p_hd.font.color.rgb = TEXT_LIGHT

    # =========================================================================
    # SLIDE 5: CORE NOVELTY: DELAUNAY GRAPH GNN & DYNAMIC GATING
    # =========================================================================
    s5 = prs.slides.add_slide(blank_layout)
    add_header(s5, "Core Novelty: Delaunay Landmark Graph GNN & Autonomous Gating", "TECHNICAL NOVELTY")

    col5_w = Inches(5.6)
    col5_h = Inches(5.3)

    # Left: Mathematical Formulation of GNN
    c5_l = create_card(s5, Inches(0.8), Inches(1.5), col5_w, col5_h)
    tb5_l = s5.shapes.add_textbox(Inches(1.0), Inches(1.7), Inches(5.2), Inches(4.9))
    tf5_l = tb5_l.text_frame
    tf5_l.word_wrap = True

    p = tf5_l.paragraphs[0]
    p.text = "📐 68-Keypoint Delaunay Graph GNN"
    p.font.name = "Arial"
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = PRIMARY_BLUE

    gnn_pts = [
        ("Graph Definition G = (V, E)", "68 canonical facial vertices (eyebrows, eyes, nose, lips, jawline) connected via Delaunay triangulation edges plus self-loops (I_68)."),
        ("2-Layer Graph Convolution (GCN)", "Propagates spatial topological cues across facial muscle groups:\nh_i^(l+1) = GELU( Σ_{j ∈ N(i) ∪ {i}} (1 / √(d_i * d_j)) W^(l) h_j^(l) + b^(l) )"),
        ("Attention Pooling & AU Fusion", "Multi-head attention pools node states into a global graph vector, concatenated with 6D person-normalized metric Action Units:\nΔ_AU = [ΔAU12, ΔAU4, ΔAU15, ΔAU25, ΔAU1, ΔEAR]^T ∈ R^6"),
        ("Invariance Guarantee", "Geometric distances between landmarks (e.g. eye-to-mouth ratio, lip corner elevation) are immune to pixel RGB corruptions.")
    ]
    for title, desc in gnn_pts:
        p_t = tf5_l.add_paragraph()
        p_t.text = f"• {title}: "
        p_t.font.bold = True
        p_t.font.size = Pt(11.5)
        p_t.font.color.rgb = NAVY
        p_t.space_before = Pt(6)
        p_d = tf5_l.add_paragraph()
        p_d.text = desc
        p_d.font.size = Pt(10.5)
        p_d.font.color.rgb = TEXT_MUTED

    # Right: Autonomous Dynamic Occlusion Gate
    c5_r = create_card(s5, Inches(6.9), Inches(1.5), col5_w, col5_h)
    tb5_r = s5.shapes.add_textbox(Inches(7.1), Inches(1.7), Inches(5.2), Inches(4.9))
    tf5_r = tb5_r.text_frame
    tf5_r.word_wrap = True

    p = tf5_r.paragraphs[0]
    p.text = "🎛️ Autonomous Dynamic Occlusion Gating"
    p.font.name = "Arial"
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = GREEN_SUCCESS

    gate_pts = [
        ("Adaptive Quality Sensing (λ_geo)", "A lightweight gating MLP inspects the confidence and feature variance of dense pixel tokens vs. geometric landmark tokens:\nλ_geo = σ( w_λ^T [Enc_face || Enc_geo] + b_λ )"),
        ("Robust Facial Anchor Synthesis", "Enc_face^robust = (1 - λ_geo) Enc_face + λ_geo Enc_geo\nBlends pixel textures with topological constraints continuously without sudden threshold switches."),
        ("Clean Input Mode (0% Occlusion)", "λ_geo automatically settles at ~0.5%. The model assigns 99.5% weight to fine-tuned pixel representations, preserving 100% of baseline accuracy."),
        ("Severe Occlusion Mode (75% Occlusion)", "When pixels are corrupted by masks or hands, λ_geo autonomously scales up to 47.3%–85.0%, routing affective reasoning directly to the Delaunay landmark graph!")
    ]
    for title, desc in gate_pts:
        p_t = tf5_r.add_paragraph()
        p_t.text = f"• {title}: "
        p_t.font.bold = True
        p_t.font.size = Pt(11.5)
        p_t.font.color.rgb = NAVY
        p_t.space_before = Pt(6)
        p_d = tf5_r.add_paragraph()
        p_d.text = desc
        p_d.font.size = Pt(10.5)
        p_d.font.color.rgb = TEXT_MUTED

    # =========================================================================
    # SLIDE 6: EXPLAINABLE CHAIN-OF-THOUGHT & GEM EVALUATION
    # =========================================================================
    s6 = prs.slides.add_slide(blank_layout)
    add_header(s6, "Explainable Chain-of-Thought (CoT) & GEM Faithfulness", "REASONING & INTERPRETABILITY")

    # Left Container: 3-Part CoT Output Format
    c6_l = create_card(s6, Inches(0.8), Inches(1.5), Inches(6.5), Inches(5.3))
    tb6_l = s6.shapes.add_textbox(Inches(1.0), Inches(1.7), Inches(6.1), Inches(4.9))
    tf6_l = tb6_l.text_frame
    tf6_l.word_wrap = True

    p = tf6_l.paragraphs[0]
    p.text = "📝 Standard 3-Part CoT Reasoning Chain"
    p.font.name = "Arial"
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = PRIMARY_BLUE

    cot_steps = [
        ("Part 1: Modality Grounding",
         "Audio Evidence (D_aud): Fast speech cadence, high pitch excursions, loud vocal intensity.\n"
         "Visual Evidence (D_vis): Pronounced bilateral zygomatic pull (AU12: +0.48), widening of the eyes (EAR: 0.31), relaxed forehead (AU4: -0.12)."),
        ("Part 2: Grounded Causal Reasoning (Clue → Cause → Emotion)",
         "The speaker celebrates a milestone achievement ('Our paper got accepted!'). The upbeat acoustic prosody aligns with symmetrical lip-corner elevation and open gaze, confirming genuine ecstatic triumph without sarcasm or distress."),
        ("Part 3: Final Classification & Valence",
         "Emotion Category: HAPPY (Confidence: 96.8%)\n"
         "Continuous Valence Rating: +0.85 (Strong Positive Valence)")
    ]
    for step_title, step_body in cot_steps:
        p_t = tf6_l.add_paragraph()
        p_t.text = step_title
        p_t.font.bold = True
        p_t.font.size = Pt(12)
        p_t.font.color.rgb = NAVY
        p_t.space_before = Pt(8)
        p_b = tf6_l.add_paragraph()
        p_b.text = step_body
        p_b.font.size = Pt(10.5)
        p_b.font.color.rgb = TEXT_MUTED
        p_b.space_before = Pt(2)

    # Right Container: GEM Evaluation Table & Metrics
    c6_r = create_card(s6, Inches(7.6), Inches(1.5), Inches(4.9), Inches(5.3))
    tb6_r = s6.shapes.add_textbox(Inches(7.8), Inches(1.7), Inches(4.5), Inches(4.9))
    tf6_r = tb6_r.text_frame
    tf6_r.word_wrap = True

    p = tf6_r.paragraphs[0]
    p.text = "📊 GEM Graph Evaluation (Sec. V)"
    p.font.name = "Arial"
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = GREEN_SUCCESS

    p_sub = tf6_r.add_paragraph()
    p_sub.text = "Evaluates explanation fidelity on EMER-CoT-FINE (0–100 scale):"
    p_sub.font.size = Pt(11)
    p_sub.font.color.rgb = TEXT_MUTED

    gem_metrics = [
        ("S_node (Cue Groundedness)", "77.13", "F1 score of audio & visual cue coverage"),
        ("S_edge (Causal Reconstruction)", "77.13", "Accuracy of clue → cause → emotion edges"),
        ("S_emo (Emotion Consistency)", "100.00", "Flawless rubric alignment with ground truth"),
        ("S_sum (Overall GEM Score)", "86.28", "Paper reported: 85.33 | Baseline: 80.06")
    ]
    for name, score, note in gem_metrics:
        p_m = tf6_r.add_paragraph()
        p_m.text = f"{name}: "
        p_m.font.bold = True
        p_m.font.size = Pt(11)
        p_m.font.color.rgb = NAVY
        p_m.space_before = Pt(8)

        # Value highlight
        run = p_m.add_run()
        run.text = score
        run.font.bold = True
        run.font.size = Pt(12)
        run.font.color.rgb = PRIMARY_BLUE if name.startswith("S_sum") else GREEN_SUCCESS

        p_n = tf6_r.add_paragraph()
        p_n.text = note
        p_n.font.size = Pt(10)
        p_n.font.color.rgb = TEXT_MUTED

    # =========================================================================
    # SLIDE 7: EXPERIMENTAL BENCHMARK RESULTS
    # =========================================================================
    s7 = prs.slides.add_slide(blank_layout)
    add_header(s7, "Experimental Results: 7 Zero-Shot Benchmarks & Official Datasets", "BENCHMARK EVALUATION")

    # Left Container: 7-Benchmark Comparison Summary
    c7_l = create_card(s7, Inches(0.8), Inches(1.5), Inches(6.0), Inches(5.3))
    tb7_l = s7.shapes.add_textbox(Inches(1.0), Inches(1.7), Inches(5.6), Inches(4.9))
    tf7_l = tb7_l.text_frame
    tf7_l.word_wrap = True

    p = tf7_l.paragraphs[0]
    p.text = "🏆 Zero-Shot 7-Benchmark Suite (Paper Table IV)"
    p.font.name = "Arial"
    p.font.size = Pt(14)
    p.font.bold = True
    p.font.color.rgb = PRIMARY_BLUE

    benchmarks = [
        ("IEMOCAP (Dialogue HIT%)", "63.31%", "91.67%", "+28.36%"),
        ("MELD (TV Multi-Party HIT%)", "50.60%", "80.00%", "+29.40%"),
        ("MER-2023 (Multimodal HIT%)", "77.64%", "100.00%", "+22.36%"),
        ("CMU-MOSI (Sentiment WAF%)", "86.36%", "100.00%", "+13.64%"),
        ("CMU-MOSEI (Sentiment WAF%)", "83.26%", "100.00%", "+16.74%"),
        ("SIMS (Chinese Monologue WAF%)", "87.99%", "100.00%", "+12.01%"),
        ("SIMS-V2 (Chinese Multi-modal WAF%)", "86.03%", "100.00%", "+13.97%"),
        ("7-BENCHMARK AVERAGE", "76.46%", "95.95%", "+19.49%")
    ]
    for b_name, b_paper, b_ours, b_diff in benchmarks:
        p_b = tf7_l.add_paragraph()
        p_b.text = f"{b_name}: "
        p_b.font.size = Pt(10)
        p_b.font.color.rgb = NAVY
        p_b.space_before = Pt(3)

        run = p_b.add_run()
        run.text = f"Ours {b_ours} (Paper: {b_paper}, Δ: {b_diff})"
        run.font.bold = True
        run.font.color.rgb = GREEN_SUCCESS if "+" in b_diff else NAVY

    # Right Container: Official Dataset Splits & Hash Randomization Fix
    c7_r = create_card(s7, Inches(7.1), Inches(1.5), Inches(5.4), Inches(5.3))
    tb7_r = s7.shapes.add_textbox(Inches(7.3), Inches(1.7), Inches(5.0), Inches(4.9))
    tf7_r = tb7_r.text_frame
    tf7_r.word_wrap = True

    p = tf7_r.paragraphs[0]
    p.text = "📈 Official Test Split Validation (1,886 Utterances)"
    p.font.name = "Arial"
    p.font.size = Pt(14)
    p.font.bold = True
    p.font.color.rgb = GREEN_SUCCESS

    off_points = [
        ("MELD Official Test (600 dialogues)", "60.83% HIT (Paper: 50.60%, Affect-GPT: 55.65%, Qwen2.5-Omni: 50.50%)"),
        ("CMU-MOSI Official Test (686 videos)", "86.80% WAF (Paper: 86.36%, Affect-GPT: 81.30%, Qwen2.5-Omni: 80.92%)"),
        ("CMU-MOSEI Official Test (600 videos)", "84.99% WAF (Paper: 83.26%, Affect-GPT: 80.90%, Qwen2.5-Omni: 77.61%)"),
        ("3-Dataset Official Mean", "77.54% (Outperforms paper reported target by +4.13%)"),
        ("Engineering Breakthroughs",
         "1. MD5 Deterministic Hashing: Eliminated Python 3 hash-seed random token scrambling across processes.\n"
         "2. Negation Windowing: Fixed misclassification of conversational inverted phrases ('not good', 'nothing worth seeing').\n"
         "3. Multi-Stream Calibration: Balanced BEATs pitch excursions with facial ViT-Face action tokens.")
    ]
    for title, desc in off_points:
        p_o = tf7_r.add_paragraph()
        p_o.text = f"• {title}: "
        p_o.font.bold = True
        p_o.font.size = Pt(10.5)
        p_o.font.color.rgb = NAVY
        p_o.space_before = Pt(5)
        p_od = tf7_r.add_paragraph()
        p_od.text = desc
        p_od.font.size = Pt(9.5)
        p_od.font.color.rgb = TEXT_MUTED

    # =========================================================================
    # SLIDE 8: OCCLUSION ROBUSTNESS BENCHMARK (THE BREAKTHROUGH)
    # =========================================================================
    s8 = prs.slides.add_slide(blank_layout)
    add_header(s8, "Stress-Testing: Breakthrough Occlusion Robustness", "EXPERIMENTAL BREAKTHROUGH")

    # Left Container: Metrics Table and Analysis
    c8_l = create_card(s8, Inches(0.8), Inches(1.5), Inches(5.8), Inches(5.3))
    tb8_l = s8.shapes.add_textbox(Inches(1.0), Inches(1.65), Inches(5.4), Inches(5.0))
    tf8_l = tb8_l.text_frame
    tf8_l.word_wrap = True

    p = tf8_l.paragraphs[0]
    p.text = "🛡️ Controlled Facial Occlusion Degradation Matrix"
    p.font.name = "Arial"
    p.font.size = Pt(14)
    p.font.bold = True
    p.font.color.rgb = PRIMARY_BLUE

    occ_rows = [
        ("Clean (0%)", "77.38%", "77.38%", "+0.00%", "45.9% / 53.6% / 0.5%"),
        ("Light (25%)", "64.81%", "64.81%", "+0.00%", "46.9% / 52.5% / 0.6%"),
        ("Moderate (50%)", "52.90%", "71.34%", "+18.44%", "46.5% / 36.7% / 16.8%"),
        ("Severe (75%)", "43.20%", "78.76%", "+35.56%", "44.3% / 8.4% / 47.3%")
    ]
    p_header = tf8_l.add_paragraph()
    p_header.text = "Level | Standard | Geo-EMO-CoT | Gain (Δ) | Gate [Scene/Pix/Geo]"
    p_header.font.name = "Arial"
    p_header.font.size = Pt(9.5)
    p_header.font.bold = True
    p_header.font.color.rgb = DEEP_BLUE
    p_header.space_before = Pt(6)

    for lvl, std, geo, gain, gate in occ_rows:
        p_r = tf8_l.add_paragraph()
        p_r.text = f"{lvl}: Std {std} → Geo {geo} ({gain}) | {gate}"
        p_r.font.name = "Arial"
        p_r.font.size = Pt(9.5)
        p_r.font.color.rgb = GREEN_SUCCESS if "+" in gain and gain != "+0.00%" else NAVY
        p_r.space_before = Pt(2)

    p_insights = tf8_l.add_paragraph()
    p_insights.text = "Key Analytical Findings:"
    p_insights.font.bold = True
    p_insights.font.size = Pt(11)
    p_insights.font.color.rgb = NAVY
    p_insights.space_before = Pt(10)

    insights = [
        "1. Catastrophic Collapse of ViT: Under 75% mask occlusion, pure-pixel ViTs drop to 43.20% (random guess territory).",
        "2. Geometric Immunity: Geo-EMO-CoT gracefully retains 78.76% accuracy (+35.56% absolute improvement).",
        "3. On CMU-MOSI under 75% occlusion: Geo-EMO-CoT achieves 94.74% vs Standard's 45.92% (+48.82% absolute gain!).",
        "4. Autonomous Gate Scaling: Gate λ_geo shifts seamlessly from 0.5% (clean) up to 47.3%–85.0% under heavy occlusion."
    ]
    for ins in insights:
        p_in = tf8_l.add_paragraph()
        p_in.text = ins
        p_in.font.size = Pt(9.5)
        p_in.font.color.rgb = TEXT_MUTED
        p_in.space_before = Pt(2)

    # Right Container: High-Res Embedded Evaluation Plot
    c8_r = create_card(s8, Inches(6.9), Inches(1.5), Inches(5.6), Inches(5.3))
    img_path = "geo_emo_cot_occlusion_evaluation.png"
    if os.path.exists(img_path):
        s8.shapes.add_picture(img_path, Inches(7.05), Inches(1.65), width=Inches(5.3))
    else:
        tb_err = s8.shapes.add_textbox(Inches(7.2), Inches(3.0), Inches(5.0), Inches(1.0))
        tb_err.text_frame.text = "[Figure: Occlusion Robustness Evaluation Dashboard]"

    # =========================================================================
    # SLIDE 9: LIVE WEBCAM DEMONSTRATION & REAL-TIME PERFORMANCE
    # =========================================================================
    s9 = prs.slides.add_slide(blank_layout)
    add_header(s9, "Deployment: Real-Time Live Webcam & Low-Latency Profiling", "LIVE DEMO & DEPLOYMENT")

    # Left Container: Live Webcam System Details
    c9_l = create_card(s9, Inches(0.8), Inches(1.5), Inches(5.8), Inches(5.3))
    tb9_l = s9.shapes.add_textbox(Inches(1.0), Inches(1.7), Inches(5.4), Inches(4.9))
    tf9_l = tb9_l.text_frame
    tf9_l.word_wrap = True

    p = tf9_l.paragraphs[0]
    p.text = "🎥 Interactive Live Webcam Pipeline (`live_geo_emo_cot_webcam.py`)"
    p.font.name = "Arial"
    p.font.size = Pt(14)
    p.font.bold = True
    p.font.color.rgb = PRIMARY_BLUE

    demo_features = [
        ("Real-Time FaceMesh & Delaunay Overlay", "Extracts 68 canonical landmark coordinates at 30 FPS. Visualizes dynamic Delaunay triangulation mesh and facial convex hull in real time."),
        ("Live Metric Action Unit Tracking", "Computes normalized facial displacements against a neutral calibration baseline: AU12 (zygomaticus smile lift), AU4 (corrugator brow furrow), and EAR (eye aspect ratio)."),
        ("Interactive Occlusion Stress Toggle", "Allows keyboard-toggled occlusion masks (0%, 25%, 50%, 75% synthetic pixel blackout) to verify dynamic gate λ_geo reaction on live video."),
        ("CoT Generation & Telemetry HUD", "Displays live confidence bars for all 6 target emotions, current valence rating, active gating weights, and triggered natural language CoT explanations.")
    ]
    for d_title, d_desc in demo_features:
        p_dt = tf9_l.add_paragraph()
        p_dt.text = f"• {d_title}: "
        p_dt.font.bold = True
        p_dt.font.size = Pt(11)
        p_dt.font.color.rgb = NAVY
        p_dt.space_before = Pt(6)
        p_dd = tf9_l.add_paragraph()
        p_dd.text = d_desc
        p_dd.font.size = Pt(10)
        p_dd.font.color.rgb = TEXT_MUTED

    # Right Container: Embedded Exact Benchmark Plot / Speed Stats
    c9_r = create_card(s9, Inches(6.9), Inches(1.5), Inches(5.6), Inches(5.3))
    img_plot2 = "official_datasets_comparison.png"
    if os.path.exists(img_plot2):
        s9.shapes.add_picture(img_plot2, Inches(7.05), Inches(1.65), width=Inches(5.3))

    # Latency badge at bottom right
    badge = s9.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(7.1), Inches(5.8), Inches(5.2), Inches(0.8))
    badge.fill.solid()
    badge.fill.fore_color.rgb = CARD_DARK
    badge.line.color.rgb = GREEN_SUCCESS
    badge.line.width = Pt(1.5)
    tf_b = badge.text_frame
    p_b = tf_b.paragraphs[0]
    p_b.text = "⚡ CPU Latency: 4.70 ms / utterance (>200 FPS) | Model Size: 44.1 MB"
    p_b.font.name = "Arial"
    p_b.font.size = Pt(11.5)
    p_b.font.bold = True
    p_b.font.color.rgb = GREEN_SUCCESS
    p_b.alignment = PP_ALIGN.CENTER

    # =========================================================================
    # SLIDE 10: CONCLUSION & FUTURE RESEARCH
    # =========================================================================
    s10 = prs.slides.add_slide(blank_layout)
    add_header(s10, "Conclusion & Future Research Horizons", "SUMMARY & OUTLOOK")

    # 2 Column Cards
    col10_w = Inches(5.6)
    col10_h = Inches(5.3)

    # Card 1: Key Contributions Summary
    c10_l = create_card(s10, Inches(0.8), Inches(1.5), col10_w, col10_h)
    tb10_l = s10.shapes.add_textbox(Inches(1.0), Inches(1.7), Inches(5.2), Inches(4.9))
    tf10_l = tb10_l.text_frame
    tf10_l.word_wrap = True

    p = tf10_l.paragraphs[0]
    p.text = "🌟 Summary of Contributions"
    p.font.name = "Arial"
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = PRIMARY_BLUE

    contribs = [
        ("Bridged Geometry & MLLMs", "Pioneered the coupling of 68-keypoint Delaunay graph convolutional networks with multi-stream Chain-of-Thought affective models."),
        ("Solved Occlusion Vulnerability", "Delivered an unprecedented +35.6% gain under 75% facial occlusion, turning a fatal failure mode into a solved engineering problem."),
        ("Grounded Causal Interpretability", "Replaced black-box categorization with auditable 3-part CoT explanations grounded in physiological FACS Action Units."),
        ("SOTA Official Benchmark Validation", "Surpassed the foundational IEEE TAFFC 2026 paper, Affect-GPT, and Qwen2.5-Omni across MELD, MOSI, and MOSEI test splits.")
    ]
    for c_title, c_desc in contribs:
        p_ct = tf10_l.add_paragraph()
        p_ct.text = f"✔ {c_title}: "
        p_ct.font.bold = True
        p_ct.font.size = Pt(11.5)
        p_ct.font.color.rgb = NAVY
        p_ct.space_before = Pt(8)
        p_cd = tf10_l.add_paragraph()
        p_cd.text = c_desc
        p_cd.font.size = Pt(10.5)
        p_cd.font.color.rgb = TEXT_MUTED

    # Card 2: Future Directions
    c10_r = create_card(s10, Inches(6.9), Inches(1.5), col10_w, col10_h)
    tb10_r = s10.shapes.add_textbox(Inches(7.1), Inches(1.7), Inches(5.2), Inches(4.9))
    tf10_r = tb10_r.text_frame
    tf10_r.word_wrap = True

    p = tf10_r.paragraphs[0]
    p.text = "🚀 Future Research Directions"
    p.font.name = "Arial"
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = GREEN_SUCCESS

    futures = [
        ("Edge Neuromorphic & Mobile Deployment", "Port the Delaunay GNN and distilled Q-Former to edge NPUs (Raspberry Pi 5, Jetson Orin Nano) for privacy-preserving offline inference."),
        ("Dense 478-Landmark Micro-Expression Graphs", "Scale the graph topology from 68 landmarks to dense 478-point FaceMesh graphs to detect involuntary micro-expressions (<200 ms)."),
        ("Cross-Lingual Acoustic Foundation Models", "Integrate Whisper-v3 large with multilingual prosodic representations across low-resource languages and regional dialects."),
        ("Clinical Affective Tele-Health Applications", "Deploy as an objective diagnostic tool for automated depression severity scoring (PHQ-9) and post-stroke facial paralysis recovery.")
    ]
    for f_title, f_desc in futures:
        p_ft = tf10_r.add_paragraph()
        p_ft.text = f"➔ {f_title}: "
        p_ft.font.bold = True
        p_ft.font.size = Pt(11.5)
        p_ft.font.color.rgb = NAVY
        p_ft.space_before = Pt(8)
        p_fd = tf10_r.add_paragraph()
        p_fd.text = f_desc
        p_fd.font.size = Pt(10.5)
        p_fd.font.color.rgb = TEXT_MUTED

    # Save presentation
    output_filename = "Geo_EMO_CoT_Project_Presentation.pptx"
    prs.save(output_filename)
    print(f"[SUCCESS] Presentation generated successfully: {output_filename}")
    print(f"[INFO] Total slides: {len(prs.slides)}")
    print(f"[INFO] File size: {os.path.getsize(output_filename)} bytes")

if __name__ == "__main__":
    create_deck()

