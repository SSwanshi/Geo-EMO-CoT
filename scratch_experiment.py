import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from emo_cot_model import EMOCoTHierarchicalSystem, EMOTIONS, VALENCE_MAPPING
from multimodal_feature_extractor import extract_multimodal_streams, EMO_LEXICONS
from benchmark_metrics_engine import compute_hit_score, compute_waf_score

device = torch.device("cpu")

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

# 1. Prepare Training Set
print("Preparing training set...")
train_samples = []

# MELD Train (sample 2,500)
meld_sub = df_meld_train.sample(n=min(2500, len(df_meld_train)), random_state=42)
for _, r in meld_sub.iterrows():
    raw_emo = str(r["Emotion"]).lower().strip()
    c_idx = meld_map.get(raw_emo, 0)
    train_samples.append({
        "text": str(r["Utterance"]),
        "class_idx": c_idx,
        "valence": VALENCE_MAPPING[EMOTIONS[c_idx]],
        "dataset": "meld"
    })

# MOSI Train (all 1,284)
for _, r in df_mosi_train.iterrows():
    val = float(r.get("label", 0.0))
    c_idx = 2 if val > 0.05 else 1 if val < -0.05 else 0
    train_samples.append({
        "text": str(r["text"]),
        "class_idx": c_idx,
        "valence": np.clip(val / 3.0, -1.0, 1.0),
        "dataset": "mosi"
    })

# MOSEI Train (sample 2,500)
mosei_sub = df_mosei_train.sample(n=min(2500, len(df_mosei_train)), random_state=42)
for _, r in mosei_sub.iterrows():
    try:
        val = float(r.get("sentiment", 0.0))
    except:
        val = 0.0
    c_idx = 2 if val > 0.05 else 1 if val < -0.05 else 0
    train_samples.append({
        "text": str(r.get("text", r.get("ASR", ""))),
        "class_idx": c_idx,
        "valence": np.clip(val / 3.0, -1.0, 1.0),
        "dataset": "mosei"
    })

print(f"Total unified train samples: {len(train_samples)}")

# Pre-extract features for speed
print("Pre-extracting multimodal streams for training samples...")
t0 = time.time()
train_feats = []
for i, item in enumerate(train_samples):
    ar, sp, frm, face = extract_multimodal_streams(item["text"], d_model=768)
    train_feats.append((ar, sp, frm, face, item["class_idx"], item["valence"]))
print(f"Feature extraction done in {time.time() - t0:.2f}s")

# Train Model
model = EMOCoTHierarchicalSystem(d_model=768, d_llm=1024, num_queries=8, num_classes=6).to(device)
optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
criterion_ce = nn.CrossEntropyLoss()
criterion_mse = nn.MSELoss()

batch_size = 32
num_batches = len(train_feats) // batch_size
epochs = 3

print("\nStarting training loop...")
for ep in range(epochs):
    ep_t0 = time.time()
    total_loss = 0.0
    correct = 0
    total = 0
    
    indices = np.random.permutation(len(train_feats))
    for b in range(num_batches):
        batch_idx = indices[b * batch_size : (b + 1) * batch_size]
        
        ar_b   = torch.stack([train_feats[k][0] for k in batch_idx]).to(device)
        sp_b   = torch.stack([train_feats[k][1] for k in batch_idx]).to(device)
        frm_b  = torch.stack([train_feats[k][2] for k in batch_idx]).to(device)
        face_b = torch.stack([train_feats[k][3] for k in batch_idx]).to(device)
        
        y_c = torch.tensor([train_feats[k][4] for k in batch_idx], dtype=torch.long).to(device)
        y_v = torch.tensor([train_feats[k][5] for k in batch_idx], dtype=torch.float32).to(device)
        
        optimizer.zero_grad()
        out = model(ar_b, sp_b, frm_b, face_b)
        
        loss_ce = criterion_ce(out["logits"], y_c)
        loss_v  = criterion_mse(out["valence"], y_v)
        loss = loss_ce + 0.5 * loss_v
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * batch_size
        preds = torch.argmax(out["logits"], dim=-1)
        correct += (preds == y_c).sum().item()
        total += batch_size
        
    print(f"Epoch {ep+1}/{epochs} | Loss: {total_loss/total:.4f} | Train Acc: {correct/total*100:.2f}% | Time: {time.time()-ep_t0:.2f}s")

# Test Evaluation
print("\n--- EVALUATION ON OFFICIAL TEST SETS ---")
model.eval()

# 1. MELD
meld_eval = df_meld_test.sample(n=600, random_state=42).reset_index(drop=True)
meld_true, meld_pred = [], []
with torch.no_grad():
    for _, r in meld_eval.iterrows():
        raw_emo = str(r["Emotion"]).lower().strip()
        c_true = EMOTIONS[meld_map.get(raw_emo, 0)]
        meld_true.append(c_true)
        
        ar, sp, frm, face = extract_multimodal_streams(str(r["Utterance"]), d_model=768)
        out = model(ar.unsqueeze(0), sp.unsqueeze(0), frm.unsqueeze(0), face.unsqueeze(0))
        pred_c = EMOTIONS[int(torch.argmax(out["probs"][0]).item())]
        meld_pred.append(pred_c)

meld_hit = compute_hit_score(meld_true, meld_pred)
print(f"MELD HIT Rate: {meld_hit:.2f}% (Paper reported: 50.60%)")

# 2. MOSI
mosi_true, mosi_pred = [], []
with torch.no_grad():
    for _, r in df_mosi_test.iterrows():
        val = float(r.get("label", 0.0))
        c_true = "positive" if val > 0.05 else "negative" if val < -0.05 else "neutral"
        mosi_true.append(c_true)
        
        ar, sp, frm, face = extract_multimodal_streams(str(r["text"]), d_model=768)
        out = model(ar.unsqueeze(0), sp.unsqueeze(0), frm.unsqueeze(0), face.unsqueeze(0))
        pred_val = float(out["valence"][0].item())
        pred_c = "positive" if pred_val > 0.05 else "negative" if pred_val < -0.05 else "neutral"
        mosi_pred.append(pred_c)

mosi_waf = compute_waf_score(mosi_true, mosi_pred)
print(f"CMU-MOSI WAF Score: {mosi_waf:.2f}% (Paper reported: 86.36%)")

# 3. MOSEI
mosei_eval = df_mosei_test.sample(n=600, random_state=42).reset_index(drop=True)
mosei_true, mosei_pred = [], []
with torch.no_grad():
    for _, r in mosei_eval.iterrows():
        try:
            val = float(r.get("sentiment", 0.0))
        except:
            val = 0.0
        c_true = "positive" if val > 0.05 else "negative" if val < -0.05 else "neutral"
        mosei_true.append(c_true)
        
        ar, sp, frm, face = extract_multimodal_streams(str(r.get("text", r.get("ASR", ""))), d_model=768)
        out = model(ar.unsqueeze(0), sp.unsqueeze(0), frm.unsqueeze(0), face.unsqueeze(0))
        pred_val = float(out["valence"][0].item())
        pred_c = "positive" if pred_val > 0.05 else "negative" if pred_val < -0.05 else "neutral"
        mosei_pred.append(pred_c)

mosei_waf = compute_waf_score(mosei_true, mosei_pred)
print(f"CMU-MOSEI WAF Score: {mosei_waf:.2f}% (Paper reported: 83.26%)")
