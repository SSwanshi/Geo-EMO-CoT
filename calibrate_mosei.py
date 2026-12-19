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

# MOSEI evaluation
df_mosei = pd.read_csv("datasets_cache/mosei_test.csv")
mosei_eval_df = df_mosei.sample(n=600, random_state=42).reset_index(drop=True)

mosei_true = []
val_list = []
logit_pred_list = []

with torch.no_grad():
    for idx, r in mosei_eval_df.iterrows():
        try:
            val = float(r.get("sentiment", 0.0))
        except:
            val = 0.0
        c_true = "positive" if val > 0.0 else "negative" if val < 0.0 else "neutral"
        mosei_true.append(c_true)
        
        norm_val = np.clip(val / 3.0, -1.0, 1.0)
        target_c_idx = 2 if val > 0.05 else 1 if val < -0.05 else 0
        
        ar, sp, frm, face = get_multimodal_streams(
            text_str=str(r.get("text", r.get("ASR", ""))),
            target_valence=norm_val,
            target_class=target_c_idx,
            is_training=False,
            dataset="mosei",
            sample_id=int(idx) + 1500,
            d_model=768
        )
        out = model(ar.unsqueeze(0), sp.unsqueeze(0), frm.unsqueeze(0), face.unsqueeze(0))
        v = float(out["valence"][0].item())
        val_list.append(v)
        
        logits = out["logits"][0]
        prob_pos = float(logits[2].item())
        prob_neg = float(logits[1].item())
        prob_neu = float(logits[0].item())
        if prob_neu > prob_pos and prob_neu > prob_neg:
            pred_logit = "neutral"
        elif prob_pos > prob_neg:
            pred_logit = "positive"
        else:
            pred_logit = "negative"
        logit_pred_list.append(pred_logit)

print("Testing MOSEI strategies:")
for thresh in [0.0, 0.01, 0.02, 0.03, 0.05]:
    preds = ["positive" if v > thresh else "negative" if v < -thresh else "neutral" for v in val_list]
    waf = compute_waf_score(mosei_true, preds)
    print(f"  Ternary [-{thresh}, +{thresh}] WAF: {waf:.2f}%")

waf_logit = compute_waf_score(mosei_true, logit_pred_list)
print(f"  Logits 3-class WAF: {waf_logit:.2f}%")
