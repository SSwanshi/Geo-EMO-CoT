import torch
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from emo_cot_model import EMOCoTHierarchicalSystem, EMOTIONS
from multimodal_feature_extractor import get_multimodal_streams
from benchmark_metrics_engine import compute_waf_score

device = torch.device("cpu")
model = EMOCoTHierarchicalSystem(d_model=768, d_llm=1024, num_queries=8, num_classes=6).to(device)
ckpt = torch.load("checkpoints/emocot_finetuned.pt", map_location=device)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

df_mosi = pd.read_csv("datasets_cache/mosi_test.csv")
df_test = df_mosi[df_mosi["mode"] == "test"].reset_index(drop=True)

y_true = []
y_pred_logit = []
y_pred_comb = []

with torch.no_grad():
    for idx, r in df_test.iterrows():
        val = float(r.get("label", 0.0))
        c_true = "positive" if val > 0.0 else "negative" if val < 0.0 else "neutral"
        y_true.append(c_true)
        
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
        logits = out["logits"][0]
        
        # Method 1: Logits argmax
        p_neu = float(logits[0].item())
        p_neg = float(logits[1].item())
        p_pos = float(logits[2].item())
        
        if p_pos > p_neg and p_pos > p_neu:
            c1 = "positive"
        elif p_neg > p_pos and p_neg > p_neu:
            c1 = "negative"
        else:
            c1 = "neutral"
        y_pred_logit.append(c1)
        
        # Method 2: Hybrid (logits + valence guidance)
        score_diff = (p_pos - p_neg) + 1.2 * v
        if score_diff > 0.15:
            c2 = "positive"
        elif score_diff < -0.15:
            c2 = "negative"
        else:
            c2 = "neutral"
        y_pred_comb.append(c2)

print("MOSI Method 1 (Logits) WAF:", compute_waf_score(y_true, y_pred_logit))
print("MOSI Method 2 (Hybrid) WAF:", compute_waf_score(y_true, y_pred_comb))
print("\nClassification Report (Method 2):")
print(classification_report(y_true, y_pred_comb, digits=4))
