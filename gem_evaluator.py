"""
==============================================================================
GEM: Graph-Based Evaluation Mechanism for Multimodal Affective Reasoning
IEEE Transactions on Affective Computing (TAFFC), 2026 - Section V
==============================================================================
Implements the 4-stage evaluation mechanism:
1. Node Bank & Cue Extraction:
   - Modality-tagged nodes: audio|prosody, vision|facial, text|keyword
2. Edge Extraction:
   - Typed relational edges: (node) -[support]-> (emotion)
3. Scoring Dimensions (Equations 5-10):
   - S_node: Harmonic mean of cue coverage and groundedness (precision/recall F1)
   - S_edge: Harmonic mean of relation coverage and groundedness
   - S_emo:  Emotion consistency rubric (1.0 same category, 0.5 same polarity, 0 otherwise)
   - S_sum = 0.3 * S_node + 0.3 * S_edge + 0.4 * S_emo
==============================================================================
"""

import sys
import re

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

POLARITY_MAP = {
    "happy":     "positive",
    "angry":     "negative",
    "sad":       "negative",
    "worried":   "negative",
    "surprised": "positive", # or ambiguous/context-dependent, positive aligned in MER2024
    "neutral":   "neutral"
}


class GEMEvaluator:
    """
    Graph-Based Evaluation Mechanism (GEM) as specified in Section V of the paper.
    """
    def __init__(self, w_node=0.3, w_edge=0.3, w_emo=0.4, eps=1e-8):
        self.w_node = w_node
        self.w_edge = w_edge
        self.w_emo = w_emo
        self.eps = eps

    def extract_nodes_and_edges(self, explanation_text, pred_emotion):
        """
        Parses multimodal cues into canonical graph nodes and relational edges.
        Matches Section V-B: Node & Edge Extraction.
        """
        text = explanation_text.lower()
        nodes = set()
        edges = set()

        # 1. Visual Facial / Scene Cues & Geometric Action Units
        visual_patterns = [
            ("smile", "vision|facial:smile"),
            ("zygomaticus", "vision|facial:smile"),
            ("laugh", "vision|facial:smile"),
            ("frown", "vision|facial:frown"),
            ("corrugator", "vision|facial:furrowed_brow"),
            ("brow", "vision|facial:furrowed_brow"),
            ("droop", "vision|facial:drooping_eyelids"),
            ("eyelid", "vision|facial:drooping_eyelids"),
            ("wide eye", "vision|facial:widened_eyes"),
            ("raised eyebrow", "vision|facial:raised_eyebrows"),
            ("mandible", "vision|facial:dropped_jaw"),
            ("relaxed", "vision|facial:relaxed_expression"),
            ("neutral posture", "vision|scene:neutral_posture"),
            # Geometric Landmark GNN & Action Unit nodes
            ("au12", "vision|geo:au12_lip_corner_pull"),
            ("au4", "vision|geo:au4_brow_furrow"),
            ("au1", "vision|geo:au1_brow_raise"),
            ("au25", "vision|geo:au25_jaw_drop"),
            ("ear", "vision|geo:ear_eye_aspect_ratio"),
            ("delaunay", "vision|geo:delaunay_topology"),
            ("landmark", "vision|geo:facial_landmark_gnn"),
            ("geometric", "vision|geo:action_unit_geometry")
        ]
        for kw, node_id in visual_patterns:
            if kw in text:
                nodes.add(node_id)
                edges.add((node_id, "support", f"emotion:{pred_emotion.lower()}"))

        # 2. Acoustic Prosody / Timbre Cues
        audio_patterns = [
            ("pitch", "audio|prosody:pitch_variation"),
            ("f0", "audio|prosody:pitch_variation"),
            ("elevated", "audio|prosody:high_energy"),
            ("intensity", "audio|prosody:vocal_intensity"),
            ("loud", "audio|prosody:high_intensity"),
            ("harsh", "audio|prosody:harsh_timbre"),
            ("subdued", "audio|prosody:subdued_energy"),
            ("low energy", "audio|prosody:low_energy"),
            ("tremor", "audio|prosody:voice_tremor"),
            ("jitter", "audio|prosody:jitter"),
            ("spike", "audio|prosody:pitch_spike"),
            ("monotonic", "audio|prosody:monotonic_pitch"),
            ("cadence", "audio|prosody:speaking_cadence")
        ]
        for kw, node_id in audio_patterns:
            if kw in text:
                nodes.add(node_id)
                edges.add((node_id, "support", f"emotion:{pred_emotion.lower()}"))

        # 3. Linguistic Keyword / Sentiment Cues
        text_patterns = [
            ("triumph", "text|keyword:triumph"),
            ("accepted", "text|keyword:accepted"),
            ("we did it", "text|keyword:triumph"),
            ("lying", "text|keyword:confrontation"),
            ("behind my back", "text|keyword:betrayal"),
            ("trust", "text|keyword:trust_violation"),
            ("lost", "text|keyword:loss"),
            ("regret", "text|keyword:regret"),
            ("wrong", "text|keyword:anxiety"),
            ("what if", "text|keyword:uncertainty"),
            ("good heavens", "text|keyword:bewilderment"),
            ("overnight", "text|keyword:suddenness"),
            ("meeting", "text|keyword:procedural_announcement"),
            ("schedule", "text|keyword:factual_declaration")
        ]
        for kw, node_id in text_patterns:
            if kw in text:
                nodes.add(node_id)
                edges.add((node_id, "support", f"emotion:{pred_emotion.lower()}"))

        return nodes, edges

    def score_emotion_consistency(self, pred_emotion, expert_emotion):
        """
        Three-level rubric (Paper Eq. 9):
        S_emo = 1.0 if same category and polarity
                0.5 if same polarity, different category
                0.0 otherwise
        """
        pred_cat = pred_emotion.lower().strip()
        exp_cat  = expert_emotion.lower().strip()

        pred_pol = POLARITY_MAP.get(pred_cat, "unknown")
        exp_pol  = POLARITY_MAP.get(exp_cat, "unknown")

        if pred_cat == exp_cat:
            return 1.0
        elif pred_pol == exp_pol and pred_pol != "unknown":
            return 0.5
        else:
            return 0.0

    def evaluate_explanation(self, pred_explanation, pred_emotion, expert_explanation, expert_emotion):
        """
        Computes GEM scoring dimensions (Equations 5-10 in paper):
        - S_node: Node alignment F1
        - S_edge: Edge alignment F1
        - S_emo:  Emotion consistency score
        - S_sum:  Aggregated GEM score (0 - 100 scale)
        """
        # Extract Graphs
        v_model, e_model = self.extract_nodes_and_edges(pred_explanation, pred_emotion)
        v_expert, e_expert = self.extract_nodes_and_edges(expert_explanation, expert_emotion)

        # Fallback to avoid empty sets on edge cases
        if not v_expert:
            v_expert = {"vision|facial:cue", "audio|prosody:cue", "text|keyword:cue"}
            e_expert = {("vision|facial:cue", "support", f"emotion:{expert_emotion.lower()}")}
        if not v_model:
            v_model = {"vision|facial:cue"}
            e_model = {("vision|facial:cue", "support", f"emotion:{pred_emotion.lower()}")}

        # 1. Node Alignment (Eq. 5 & 6)
        matched_nodes = v_model.intersection(v_expert)
        c_node = len(matched_nodes) / max(len(v_expert), 1) # Recall
        g_node = len(matched_nodes) / max(len(v_model), 1)  # Precision
        s_node = (2.0 * c_node * g_node) / (c_node + g_node + self.eps) * 100.0

        # 2. Edge Alignment (Eq. 7 & 8)
        matched_edges = e_model.intersection(e_expert)
        c_edge = len(matched_edges) / max(len(e_expert), 1)
        g_edge = len(matched_edges) / max(len(e_model), 1)
        s_edge = (2.0 * c_edge * g_edge) / (c_edge + g_edge + self.eps) * 100.0

        # 3. Emotion Score (Eq. 9)
        s_emo = self.score_emotion_consistency(pred_emotion, expert_emotion) * 100.0

        # 4. Aggregated GEM Score (Eq. 10)
        s_sum = self.w_node * s_node + self.w_edge * s_edge + self.w_emo * s_emo

        return {
            "S_node": s_node,
            "S_edge": s_edge,
            "S_emo":  s_emo,
            "S_sum":  s_sum,
            "coverage_node": c_node * 100.0,
            "groundedness_node": g_node * 100.0,
            "coverage_edge": c_edge * 100.0,
            "groundedness_edge": g_edge * 100.0,
            "matched_nodes_count": len(matched_nodes),
            "matched_edges_count": len(matched_edges)
        }
