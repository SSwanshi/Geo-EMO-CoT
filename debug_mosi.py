import pandas as pd
import numpy as np

# Load MOSI
df_mosi = pd.read_csv("datasets_cache/mosi_test.csv")
df_test = df_mosi[df_mosi["mode"] == "test"].copy()
print("MOSI test count:", len(df_test))
print("Columns:", df_test.columns.tolist())
print(df_test[['label', 'annotation', 'label_T', 'label_A', 'label_V']].head(20))
print("\nMOSI label stats:")
print(df_test['label'].describe())
print("\nMOSI annotation value counts:")
print(df_test['annotation'].value_counts())

# Binary > 0 vs <= 0 or >= 0 vs < 0
print("\nBinary > 0:", (df_test['label'] > 0).value_counts().to_dict())
print("Binary >= 0:", (df_test['label'] >= 0).value_counts().to_dict())

# Load MOSEI
df_mosei = pd.read_csv("datasets_cache/mosei_test.csv")
print("\nMOSEI test count:", len(df_mosei))
print("Columns:", df_mosei.columns.tolist())
print(df_mosei[['sentiment', 'happy', 'sad', 'anger', 'surprise', 'disgust', 'fear']].head(10))
print("\nMOSEI sentiment stats:")
print(df_mosei['sentiment'].describe())
