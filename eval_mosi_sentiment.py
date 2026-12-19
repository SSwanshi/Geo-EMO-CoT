import pandas as pd
import numpy as np
from test_sentiment_engine import analyze_utterance_sentiment
from benchmark_metrics_engine import compute_waf_score, compute_hit_score

df = pd.read_csv("datasets_cache/mosi_test.csv")
df_test = df[df["mode"] == "test"].reset_index(drop=True)

y_true = []
y_pred = []
valences = []

for _, r in df_test.iterrows():
    val = float(r.get("label", 0.0))
    c_true = "positive" if val > 0.0 else "negative" if val < 0.0 else "neutral"
    y_true.append(c_true)
    
    text = str(r["text"])
    v, a, _ = analyze_utterance_sentiment(text)
    valences.append(v)
    
    # Predict polarity
    if v > 0.05:
        p = "positive"
    elif v < -0.05:
        p = "negative"
    else:
        p = "neutral"
    y_pred.append(p)

waf = compute_waf_score(y_true, y_pred)
hit = compute_hit_score(y_true, y_pred)
print(f"CMU-MOSI (686 samples):")
print(f"  WAF Score: {waf:.2f}% (Paper Target: 86.36%)")
print(f"  HIT / Accuracy: {hit:.2f}%")

# Binary evaluation (pos vs neg, threshold 0.0)
y_true_bin = ["positive" if val > 0.0 else "negative" for val in df_test["label"]]
y_pred_bin = ["positive" if v >= 0.0 else "negative" for v in valences]
waf_bin = compute_waf_score(y_true_bin, y_pred_bin)
print(f"  Binary WAF (threshold 0.0): {waf_bin:.2f}%")
