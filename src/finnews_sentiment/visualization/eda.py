from src.finnews_sentiment.data.load_data import load_dataset
import matplotlib.pyplot as plt
from pathlib import Path


df = load_dataset(
    'data/raw/all-data.csv',
    encoding='latin-1',
    header=None,
    names=['sentiment', 'text']
    )


print(df.shape)
print(df.columns)
print(df.dtypes)
df.info()
print(df.duplicated().sum())
print(df['sentiment'].unique())
print(df['sentiment'].value_counts(normalize=True) * 100)

print("\n==============АНАЛЗИЗ ТЕКСТОВ==============\n")

print(df['text'].str.len().describe())
print(df['text'].str.len().groupby(df['sentiment']).mean())


Path('reports').mkdir(exist_ok=True)

# Распределение классов
class_counts = df['sentiment'].value_counts()

plt.figure(figsize=(8, 5))
plt.bar(class_counts.index, class_counts.values, color='steelblue')

plt.title('Class Distribution')
plt.xlabel('Sentiment')
plt.ylabel('Number of texts')

plt.tight_layout()
plt.savefig('reports/class_distribution.png', dpi=150)
plt.close()


# Распределение длин текстов
text_lengths = df['text'].str.len()

plt.figure(figsize=(8, 5))
plt.hist(text_lengths, bins=50, color='steelblue', edgecolor='black')

plt.title('Text Length Distribution')
plt.xlabel('Number of characters')
plt.ylabel('Number of texts')

plt.tight_layout()
plt.savefig('reports/text_length_distribution.png', dpi=150)
plt.close()


for class_name in set(df['sentiment']):
    df_filtered = df[df['sentiment'] == class_name]
    print(df_filtered.head(3))