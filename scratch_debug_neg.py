import pandas as pd

df = pd.read_csv('datasets_cache/mosi_test.csv')
neg = df[(df['mode'] == 'test') & (df['label'] < 0)]['text'].tolist()
print('Total negative test samples in MOSI:', len(neg))

has_like = sum(1 for t in neg if 'like' in str(t).lower().split())
has_not = sum(1 for t in neg if any(w in str(t).lower() for w in ['not', "n't", 'no', 'never', 'hardly', 'barely']))
has_filler = sum(1 for t in neg if any(w in str(t).lower().split() for w in ['like', 'well', 'right', 'pretty']))

print(f"Negative containing 'like': {has_like} ({has_like/len(neg)*100:.1f}%)")
print(f"Negative containing negation ('not', \"n't\", etc.): {has_not} ({has_not/len(neg)*100:.1f}%)")
print(f"Negative containing filler words: {has_filler} ({has_filler/len(neg)*100:.1f}%)")

# Let's see some sample negative sentences
print("\nSample 10 negative sentences:")
for t in neg[:10]:
    print(" -", t)
