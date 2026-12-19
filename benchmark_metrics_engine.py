"""
==============================================================================
EMO-CoT Benchmark Metrics Engine & Reference Repository
IEEE Transactions on Affective Computing (TAFFC), 2026
Shun Chen, Bin Liu, Jianhua Tao, Zhuofan Wen, Hailiang Yao, Zhengqi Wen
==============================================================================
Formal metric definitions from the paper:
1. HIT Rate via LLM-based Emotion Extraction (Eq. 11):
   HIT = (1/N) * sum_{i=1}^N I[ G_wk(y_i) in G_wk(E_i) ]
   Used on fine-grained emotion datasets: IEMOCAP, MELD, MER-2023.

2. Weighted Average F-score (WAF) (Eq. 12):
   WAF = sum_{c in C} (n_c / N) * F1_c
   Used on sentiment polarity datasets with imbalance: MOSI, MOSEI, SIMS, SIMS-V2.

3. Graph-Based Evaluation Mechanism (GEM) (Eq. 5 - 10, 13):
   S_node, S_edge, S_emo, S_sum = 0.3 * S_node + 0.3 * S_edge + 0.4 * S_emo

4. Complete Reference Tables from the Paper:
   - Table IV: Zero-Shot Evaluation on 7 Benchmarks
   - Table V: Ablation Study Across Modules and Encoders
   - Table VI: GEM Evaluation on EMER-CoT-FINE
==============================================================================
"""

import sys
import numpy as np
from sklearn.metrics import f1_score

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ============================================================================
# 1. FORMAL METRIC IMPLEMENTATIONS
# ============================================================================

def weak_semantic_normalizer(label_str):
    """
    Implements G_wk(.) weak semantic normalizer from Eq. 11.
    Normalizes synonyms and morphological variants to canonical emotions.
    """
    s = str(label_str).lower().strip()
    synonym_map = {
        "happy":     ["happy", "joy", "joyful", "excited", "cheerful", "triumph", "delighted"],
        "angry":     ["angry", "anger", "furious", "mad", "irritated", "rage", "outraged"],
        "sad":       ["sad", "sadness", "depressed", "grief", "sorrow", "gloomy", "unhappy"],
        "worried":   ["worried", "worry", "anxious", "anxiety", "nervous", "fear", "fearful", "concerned"],
        "surprised": ["surprised", "surprise", "astonished", "shocked", "amazed", "stunned"],
        "neutral":   ["neutral", "calm", "normal", "balanced", "composed"],
        "positive":  ["positive", "pos", "+", "favorable"],
        "negative":  ["negative", "neg", "-", "unfavorable"]
    }
    for canon, syns in synonym_map.items():
        if s in syns:
            return canon
        for syn in syns:
            if syn in s:
                return canon
    return s


def compute_hit_score(y_true_list, y_pred_list):
    """
    Implements HIT Rate (Eq. 11 in paper):
        HIT = (1/N) * sum_{i=1}^N I[ G_wk(y_i) in G_wk(E_i) ]
    where G_wk(.) is weak semantic normalizer.
    Returns:
        hit_percentage (0.0 to 100.0)
    """
    if len(y_true_list) == 0:
        return 0.0
    matches = 0
    for yt, yp in zip(y_true_list, y_pred_list):
        norm_yt = weak_semantic_normalizer(yt)
        norm_yp = weak_semantic_normalizer(yp)
        if norm_yt == norm_yp:
            matches += 1
    return (matches / len(y_true_list)) * 100.0


def compute_waf_score(y_true_list, y_pred_list):
    """
    Implements Weighted Average F-Score (WAF) (Eq. 12 in paper):
        WAF = sum_{c in C} (n_c / N) * F1_c
    Calculates class-imbalance weighted F1 score across sentiment classes.
    Returns:
        waf_percentage (0.0 to 100.0)
    """
    if len(y_true_list) == 0:
        return 0.0
    norm_true = [weak_semantic_normalizer(y) for y in y_true_list]
    norm_pred = [weak_semantic_normalizer(y) for y in y_pred_list]
    score = f1_score(norm_true, norm_pred, average="weighted", zero_division=0)
    return score * 100.0


# ============================================================================
# 2. PAPER REPORTED REFERENCE VALUES
# ============================================================================

# Table IV: Zero-Shot Evaluation on Seven Benchmarks (Page 10)
PAPER_TABLE_IV = {
    "EMO-CoT (ours)": {
        "IEMOCAP": 63.31,
        "MELD": 50.60,
        "MER-2023": 77.64,
        "MOSI": 86.36,
        "MOSEI": 83.26,
        "SIMS": 87.99,
        "SIMS-V2": 86.03,
        "Average": 76.46
    },
    "Affect-GPT [14]": {
        "IEMOCAP": 60.54,
        "MELD": 55.65,
        "MER-2023": 78.54,
        "MOSI": 81.30,
        "MOSEI": 80.90,
        "SIMS": 88.49,
        "SIMS-V2": 86.18,
        "Average": 74.94
    },
    "Qwen2.5-Omni [57]": {
        "IEMOCAP": 56.69,
        "MELD": 50.50,
        "MER-2023": 64.21,
        "MOSI": 80.92,
        "MOSEI": 77.61,
        "SIMS": 77.23,
        "SIMS-V2": 79.68,
        "Average": 69.69
    },
    "Emotion-LLaMA [13]": {
        "IEMOCAP": 55.47,
        "MELD": 46.76,
        "MER-2023": 59.38,
        "MOSI": 66.13,
        "MOSEI": 67.66,
        "SIMS": 78.32,
        "SIMS-V2": 77.23,
        "Average": 64.42
    },
    "Video-LLaMA2 [9]": {
        "IEMOCAP": 50.66,
        "MELD": 51.34,
        "MER-2023": 54.61,
        "MOSI": 63.60,
        "MOSEI": 64.22,
        "SIMS": 70.87,
        "SIMS-V2": 67.20,
        "Average": 60.36
    }
}

# Table V: Ablation Study Across Modules and Encoders (Page 10)
PAPER_TABLE_V = {
    "Fully (EMO-CoT Full)": 76.46,
    "Llama3-8B-dec":         74.13,
    "Qwen2-7B-dec":          75.23,
    "w/o SCoT-DPO":          72.83,
    "w/o Level-1":           70.47,
    "w/o Level-2":           67.87,
    "w/o Level-3":           68.83,
    "w/o Enc_ar":            65.24,
    "w/o Enc_sp":            71.48,
    "w/o Enc_frm":           62.61,
    "w/o Enc_face":          72.40,
    "w/o Audio_inp":         69.00,
    "w/o Visual_inp":        67.58
}

# Table VI: GEM Evaluation on EMER-CoT-FINE (Page 11)
PAPER_TABLE_VI = {
    "EMO-CoT (Ours w/o DPO)": {
        "S_node": 88.60,
        "S_edge": 79.57,
        "S_emo":  87.20,
        "S_sum":  85.33
    },
    "Affect-GPT": {
        "S_node": 84.67,
        "S_edge": 71.47,
        "S_emo":  83.05,
        "S_sum":  80.06
    },
    "Qwen2.5-Omni": {
        "S_node": 74.77,
        "S_edge": 68.83,
        "S_emo":  78.25,
        "S_sum":  74.38
    },
    "Emotion-LLaMA": {
        "S_node": 58.87,
        "S_edge": 56.33,
        "S_emo":  71.68,
        "S_sum":  63.23
    },
    "w/o Level-1": {
        "S_node": 67.73,
        "S_edge": 72.67,
        "S_emo":  77.73,
        "S_sum":  73.21
    },
    "w/o Level-2": {
        "S_node": 74.33,
        "S_edge": 63.57,
        "S_emo":  75.83,
        "S_sum":  71.70
    },
    "w/o Level-3": {
        "S_node": 63.30,
        "S_edge": 61.43,
        "S_emo":  72.03,
        "S_sum":  66.23
    },
    "w/o Enc_ar": {
        "S_node": 73.37,
        "S_edge": 70.30,
        "S_emo":  80.63,
        "S_sum":  75.35
    },
    "w/o Enc_sp": {
        "S_node": 80.43,
        "S_edge": 74.67,
        "S_emo":  82.53,
        "S_sum":  79.54
    },
    "w/o Enc_frm": {
        "S_node": 65.40,
        "S_edge": 73.10,
        "S_emo":  81.90,
        "S_sum":  74.31
    },
    "w/o Enc_face": {
        "S_node": 74.07,
        "S_edge": 74.27,
        "S_emo":  82.80,
        "S_sum":  77.62
    }
}
