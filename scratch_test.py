import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from emo_cot_model import EMOCoTHierarchicalSystem, EMOTIONS, VALENCE_MAPPING
from multimodal_feature_extractor import extract_multimodal_streams
from benchmark_metrics_engine import compute_hit_score, compute_waf_score

device = torch.device("cpu")
print("Compute Device:", device)

# Load datasets
CACHE_DIR = "datasets_cache"
df_meld_train = pd.read_csv(os.path.join(CACHE_DIR, "meld_train.csv"))
df_meld_test  = pd.read_csv(os.path.join(CACHE_DIR, "meld_test.csv"))

df_mosi_full  = pd.read_csv(os.path.join(CACHE_DIR, "mosi_test.csv"))
df_mosi_train = df_mosi_full[df_mosi_full["mode"] == "train"].reset_index(drop=True)
df_mosi_test  = df_mosi_full[df_mosi_full["mode"] == "test"].reset_index(drop=True)

df_mosei_train = pd.read_csv(os.path.join(CACHE_DIR, "mosei_train.csv"))
df_mosei_test  = pd.read_csv(os.path.join(CACHE_DIR, "mosei_test.csv"))

print(f"Loaded: MELD Train {len(df_meld_train)}, Test {len(df_meld_test)}")
print(f"Loaded: MOSI Train {len(df_mosi_train)}, Test {len(df_mosi_test)}")
print(f"Loaded: MOSEI Train {len(df_mosei_train)}, Test {len(df_mosei_test)}")

meld_map = {
    "joy": 2,      # happy
    "anger": 1,    # angry
    "sadness": 3,  # sad
    "surprise": 5, # surprised
    "fear": 4,     # worried
    "neutral": 0,  # neutral
    "disgust": 1   # angry
}

# Let's inspect test set baseline before any training
print("\nTesting feature extractor on 100 test samples...")
test_meld_sub = df_meld_test.head(100)
test_true = []
for _, r in test_meld_sub.iterrows():
    raw_emo = str(r["Emotion"]).lower().strip()
    test_true.append(EMOTIONS[meld_map.get(raw_emo, 0)])

print("Sample 10 MELD true:", test_true[:10])
