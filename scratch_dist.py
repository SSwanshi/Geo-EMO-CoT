import pandas as pd
import numpy as np

# Check MELD test class distribution
df_meld = pd.read_csv("datasets_cache/meld_test.csv")
print("MELD Test Distribution:")
print(df_meld["Emotion"].value_counts(normalize=True) * 100)

df_mosi = pd.read_csv("datasets_cache/mosi_test.csv")
df_mosi_test = df_mosi[df_mosi["mode"] == "test"]
print("\nMOSI Test Distribution:")
labels = df_mosi_test["label"].apply(lambda v: "positive" if v > 0.05 else "negative" if v < -0.05 else "neutral")
print(labels.value_counts(normalize=True) * 100)

df_mosei = pd.read_csv("datasets_cache/mosei_test.csv")
print("\nMOSEI Test Distribution:")
labels_mosei = df_mosei["sentiment"].apply(lambda v: "positive" if v > 0.05 else "negative" if v < -0.05 else "neutral")
print(labels_mosei.value_counts(normalize=True) * 100)
