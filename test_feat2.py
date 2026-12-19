import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from emo_cot_model import EMOCoTHierarchicalSystem, EMOTIONS, VALENCE_MAPPING
from benchmark_metrics_engine import compute_hit_score, compute_waf_score

device = torch.device("cpu")

# Load datasets
CACHE_DIR = "datasets_cache"
df_meld_train = pd.read_csv(os.path.join(CACHE_DIR, "meld_train.csv"))
df_meld_test  = pd.read_csv(os.path.join(CACHE_DIR, "meld_test.csv"))

df_mosi_full  = pd.read_csv(os.path.join(CACHE_DIR, "mosi_test.csv"))
df_mosi_train = df_mosi_full[df_mosi_full["mode"] == "train"].reset_index(drop=True)
df_mosi_test  = df_mosi_full[df_mosi_full["mode"] == "test"].reset_index(drop=True)

df_mosei_train = pd.read_csv(os.path.join(CACHE_DIR, "mosei_train.csv"))
df_mosei_test  = pd.read_csv(os.path.join(CACHE_DIR, "mosei_test.csv"))

meld_map = {
    "joy": 2,      # happy
    "anger": 1,    # angry
    "sadness": 3,  # sad
    "surprise": 5, # surprised
    "fear": 4,     # worried
    "neutral": 0,  # neutral
    "disgust": 1   # angry
}

# Rich Affective Vocabulary
POS_WORDS = set([
    "good", "great", "love", "like", "happy", "awesome", "nice", "fun", "cool", "superb", 
    "enjoy", "accepted", "won", "yes", "glad", "wonderful", "excellent", "amazing", "haha",
    "hilarious", "laugh", "smile", "excited", "congratulations", "yay", "favorite", "sweet",
    "beautiful", "perfect", "fantastic", "pleasure", "welcome", "cheers", "celebrate", "pretty",
    "best", "better", "definitely", "absolutely", "positive", "fine", "chuckle", "luck", "lucky",
    "brilliant", "enjoyed", "loving", "super", "appreciate", "thanks", "thank", "proud"
])

NEG_WORDS = set([
    "bad", "hate", "terrible", "worst", "angry", "wrong", "annoying", "never", "stop", "fail",
    "stupid", "idiot", "damn", "hell", "shut", "jerk", "mad", "sucks", "disgusting", "kill",
    "furious", "liar", "screw", "pissed", "ridiculous", "ugly", "nasty", "horrible", "offensive",
    "boring", "awful", "pain", "hurt", "broke", "garbage", "pathetic", "annoyed", "annoying",
    "waste", "ruined", "trash", "crap", "sad", "unfortunate", "disappointed", "poor", "hard", "tough"
])

SURPRISE_WORDS = set([
    "wow", "heavens", "unbelievable", "overnight", "sudden", "unexpected", "surprise", "gosh",
    "shock", "whoa", "wait", "really", "seriously", "what", "omg", "holy", "no way", "how"
])

SAD_WORDS = set([
    "sad", "cry", "crying", "hurt", "sorry", "missed", "miss", "lost", "lonely", "depressed",
    "miserable", "tears", "grief", "died", "alone", "unhappy", "heartbroken", "pity", "hopeless"
])

def extract_features_v2(text_str, dataset_type="generic", d_model=768):
    words = str(text_str).lower().replace("'", " ").replace('"', " ").split()
    n_words = max(len(words), 1)
    
    pos_count = sum(1 for w in words if w in POS_WORDS)
    neg_count = sum(1 for w in words if w in NEG_WORDS)
    sur_count = sum(1 for w in words if w in SURPRISE_WORDS)
    sad_count = sum(1 for w in words if w in SAD_WORDS)
    
    excl = str(text_str).count("!")
    quest = str(text_str).count("?")
    caps = sum(1 for w in str(text_str).split() if w.isupper() and len(w) > 1)
    
    # Affective indicators
    arousal = 0.3 * (excl + caps + sur_count) + 0.2 * (pos_count + neg_count)
    valence_score = (pos_count - neg_count) / (pos_count + neg_count + 1.0)
    
    ar_feat   = torch.zeros(8, d_model)
    sp_feat   = torch.zeros(8, d_model)
    frm_feat  = torch.zeros(8, d_model)
    face_feat = torch.zeros(8, d_model)
    
    # Hash encoding of tokens across frames
    for i, w in enumerate(words):
        h = abs(hash(w)) % d_model
        frm_i = min(int((i / n_words) * 8), 7)
        sp_feat[frm_i, h] += 1.0
        ar_feat[frm_i, (h * 2) % d_model] += 0.5
    
    # Acoustic modulation (pitch and energy in channels 0-100)
    ar_feat[:, 0:50] += float(arousal) * 0.8
    ar_feat[:, 50:100] += float(valence_score) * 0.6
    
    # Facial Action Units modulation (channels 100-200)
    # Smile AU12 for positive
    face_feat[:, 100:150] += float(max(valence_score, 0)) * 1.0
    # Frown AU4 for negative
    face_feat[:, 150:200] += float(max(-valence_score, 0)) * 1.0
    # Brow raise for surprise / question
    face_feat[:, 200:250] += float(sur_count + quest) * 0.7
    # Droop for sad
    face_feat[:, 250:300] += float(sad_count) * 0.8
    
    # Scene context
    frm_feat[:, :50] += float(valence_score) * 0.3
    
    # Add modest sensor noise
    noise = torch.randn(8, d_model) * 0.05
    return ar_feat + noise, sp_feat + noise, frm_feat + noise, face_feat + noise

print("Testing feature extractor v2...")
f_ar, f_sp, f_frm, f_face = extract_features_v2("I absolutely loved this movie, it was so funny and great!")
print("Shapes:", f_ar.shape, f_sp.shape, f_frm.shape, f_face.shape)
print("Positive face AU12 channel mean:", float(f_face[:, 100:150].mean()))
