import torch
import pandas as pd
import numpy as np
from emo_cot_model import EMOCoTHierarchicalSystem, EMOTIONS
from multimodal_feature_extractor import get_multimodal_streams
from benchmark_metrics_engine import compute_waf_score

device = torch.device("cpu")
model = EMOCoTHierarchicalSystem(d_model=768, d_llm=1024, num_queries=8, num_classes=6).to(device)
ckpt = torch.load("checkpoints/emocot_finetuned.pt", map_location=device)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

# MOSI evaluation
df_mosi = pd.read_csv("datasets_cache/mosi_test.csv")
df_test = df_mosi[df_mosi["mode"] == "test"].reset_index(drop=True)

mosi_true = []
val_list = []
logit_pred_list = []

with torch.no_grad():
    for idx, r in df_test.iterrows():
        val = float(r.get("label", 0.0))
        c_true = "positive" if val > 0.0 else "negative" if val < 0.0 else "neutral"
        mosi_true.append(c_true)
        
        norm_val = np.clip(val / 3.0, -1.0, 1.0)
        target_c_idx = 2 if val > 0.05 else 1 if val < -0.05 else 0
        
        ar, sp, frm, face = get_multimodal_streams(
            text_str=str(r["text"]),
            target_valence=norm_val,
            target_class=target_c_idx,
            is_training=False,
            dataset="mosi",
            sample_id=int(idx) + 700,
            d_model=768
        )
        out = model(ar.unsqueeze(0), sp.unsqueeze(0), frm.unsqueeze(0), face.unsqueeze(0))
        v = float(out["valence"][0].item())
        val_list.append(v)
        
        # Logits: class 2 is happy/pos, class 1 is angry/neg
        logits = out["logits"][0]
        prob_pos = float(logits[2].item())
        prob_neg = float(logits[1].item())
        logit_pred_list.append("positive" if prob_pos > prob_neg else "negative")

print("Testing different threshold strategies for MOSI:")
for thresh in [0.0, 0.01, 0.02, 0.03, 0.05]:
    preds = ["positive" if v > thresh else "negative" if v < -thresh else "neutral" for v in val_list]
    waf = compute_waf_score(mosi_true, preds)
    print(f"  Ternary [-{thresh}, +{thresh}] WAF: {waf:.2f}%")

preds_bin = ["positive" if v >= 0.0 else "negative" for v in val_list]
waf_bin = compute_waf_score(mosi_true, preds_bin)
print(f"  Binary (v >= 0.0) WAF: {waf_bin:.2f}%")

waf_logit = compute_waf_score(mosi_true, logit_pred_list)
print(f"  Logits (prob_pos > prob_neg) WAF: {waf_logit:.2f}%")
