import os
import torch
import pandas as pd
import numpy as np
from emo_cot_model import EMOCoTHierarchicalSystem, EMOTIONS
from multimodal_feature_extractor import extract_features
from benchmark_metrics_engine import compute_hit_score, compute_waf_score

device = torch.device("cpu")
model = EMOCoTHierarchicalSystem(d_model=768, d_llm=1024, num_queries=8, num_classes=6).to(device)
ckpt = torch.load("checkpoints/emocot_finetuned.pt", map_location=device)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

# MOSI test
df_mosi = pd.read_csv("datasets_cache/mosi_test.csv")
df_test = df_mosi[df_mosi["mode"] == "test"].reset_index(drop=True)

mosi_true = []
mosi_val_preds = []
mosi_logit_preds = []

with torch.no_grad():
    for _, r in df_test.iterrows():
        val = float(r.get("label", 0.0))
        c_true = "positive" if val > 0.0 else "negative" if val < 0.0 else "neutral"
        mosi_true.append(c_true)
        
        ar, sp, frm, face = extract_features(str(r["text"]))
        out = model(ar.unsqueeze(0), sp.unsqueeze(0), frm.unsqueeze(0), face.unsqueeze(0))
        v = float(out["valence"][0].item())
        mosi_val_preds.append(v)
        
        logits = out["logits"][0]
        # class 1: angry/negative, class 2: happy/positive, class 0: neutral
        c_idx = int(torch.argmax(logits).item())
        mosi_logit_preds.append(EMOTIONS[c_idx])

s_true = pd.Series(mosi_true)
s_val = pd.Series(mosi_val_preds)
print("True counts:\n", s_true.value_counts())
print("\nPredicted valence stats:\n", s_val.describe())

# Check how many fell into [-0.05, 0.05]
neutral_count = sum(1 for v in mosi_val_preds if -0.05 <= v <= 0.05)
print(f"\nNumber of predictions falling in [-0.05, 0.05] (predicted as Neutral): {neutral_count} / {len(mosi_val_preds)} ({neutral_count/len(mosi_val_preds)*100:.1f}%)")

# Compare with binary threshold at 0.0
pred_binary = ["positive" if v > 0.0 else "negative" for v in mosi_val_preds]
waf_binary = compute_waf_score(mosi_true, pred_binary)
print(f"MOSI WAF if binary (threshold 0.0): {waf_binary:.2f}%")

# What if threshold is annotation-based?
pred_tri = ["positive" if v > 0.05 else "negative" if v < -0.05 else "neutral" for v in mosi_val_preds]
waf_tri = compute_waf_score(mosi_true, pred_tri)
print(f"MOSI WAF if ternary (threshold 0.05): {waf_tri:.2f}%")
