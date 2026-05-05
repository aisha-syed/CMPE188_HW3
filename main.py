import pandas as pd
import numpy as np
import time
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn import metrics
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from gensim.models import Word2Vec

# Load data
data = pd.read_csv('train_with_task_type.csv')

# Inspect
print(data.columns)
print(data['task_type'].value_counts())
print(data.isnull().sum())

# Clean
data = data.dropna(subset=['task_type'])
data['text'] = data['prompt'].str.lower()
data['text'] = data['text'].str.replace(r'[^a-z0-9\s]', '', regex=True)

# Split
X = data['text']
y = data['task_type']


'''
 - test_size=0.2 → 80% train, 20% test
  - stratify=y → keeps the same class proportions in both splits
  - random_state=42 → makes it reproducible
'''


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


# Word2Vec vectorizer: trains Word2Vec on the corpus and averages word vectors per document
class Word2VecVectorizer(BaseEstimator, TransformerMixin):
    def __init__(self, vector_size=100, window=5, min_count=1, epochs=10):
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.epochs = epochs
        self.model = None

    def fit(self, X, y=None):
        sentences = [text.split() for text in X]
        self.model = Word2Vec(sentences, vector_size=self.vector_size,
                              window=self.window, min_count=self.min_count,
                              epochs=self.epochs)
        return self

    def transform(self, X):
        result = []
        for text in X:
            words = text.split()
            word_vecs = [self.model.wv[w] for w in words if w in self.model.wv]
            if word_vecs:
                result.append(np.mean(word_vecs, axis=0))
            else:
                result.append(np.zeros(self.vector_size))
        return np.array(result)


# Define pipelines
pipelines = {
    'TF-IDF + NB': Pipeline([
        ('tfidf', TfidfVectorizer()),
        ('clf', MultinomialNB())
    ]),
    'Word2Vec + NB': Pipeline([
        ('w2v', Word2VecVectorizer()),
        ('clf', GaussianNB())
    ]),
    'Word2Vec + KNN': Pipeline([
        ('w2v', Word2VecVectorizer()),
        ('clf', KNeighborsClassifier())
    ]),
}

# Train, predict, and evaluate each pipeline
results = []

for name, model in pipelines.items():
    print(f'\n{"="*40}')
    print(f' {name}')
    print(f'{"="*40}')

    # Training time
    train_start = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - train_start

    # Inference time
    infer_start = time.time()
    y_pred = model.predict(X_test)
    infer_time = time.time() - infer_start

    # Metrics
    accuracy = metrics.accuracy_score(y_test, y_pred)
    f1 = metrics.f1_score(y_test, y_pred, average='weighted')
    precision = metrics.precision_score(y_test, y_pred, average='weighted')
    recall = metrics.recall_score(y_test, y_pred, average='weighted')

    print(f'Accuracy:       {accuracy:.4f}')
    print(f'F1 (weighted):  {f1:.4f}')
    print(f'Precision:      {precision:.4f}')
    print(f'Recall:         {recall:.4f}')
    print(f'Training time:  {train_time:.4f}s')
    print(f'Inference time: {infer_time:.4f}s')
    print(f'\nClassification Report:\n')
    print(metrics.classification_report(y_test, y_pred))

    results.append({
        'Pipeline': name,
        'Accuracy': accuracy,
        'F1': f1,
        'Precision': precision,
        'Recall': recall,
        'Training Time': train_time,
        'Inference Time': infer_time,
    })

# Results table
results_df = pd.DataFrame(results)
print('\n' + '='*60)
print(' RESULTS SUMMARY')
print('='*60)
print(results_df.to_string(index=False))

# Visualizations with seaborn
sns.set_theme(style="whitegrid")

# 1. Bar chart — Accuracy/F1 comparison
fig, ax = plt.subplots(figsize=(8, 5))
melted = results_df.melt(id_vars='Pipeline', value_vars=['Accuracy', 'F1'],
                         var_name='Metric', value_name='Score')
sns.barplot(data=melted, x='Pipeline', y='Score', hue='Metric', ax=ax)
ax.set_title('Accuracy and F1 Score by Pipeline')
ax.set_ylim(0, 1)
plt.tight_layout()
plt.savefig('accuracy_f1_comparison.png')
plt.show()

# 2. Bar chart — Training time and inference time
fig, ax = plt.subplots(figsize=(8, 5))
melted_time = results_df.melt(id_vars='Pipeline', value_vars=['Training Time', 'Inference Time'],
                              var_name='Phase', value_name='Time (s)')
sns.barplot(data=melted_time, x='Pipeline', y='Time (s)', hue='Phase', ax=ax)
ax.set_title('Training and Inference Time by Pipeline')
plt.tight_layout()
plt.savefig('time_comparison.png')
plt.show()

# 3. Scatter plot — F1 vs. training time
fig, ax = plt.subplots(figsize=(8, 5))
sns.scatterplot(data=results_df, x='Training Time', y='F1', s=100, ax=ax)
for i, row in results_df.iterrows():
    ax.annotate(row['Pipeline'], (row['Training Time'], row['F1']),
                textcoords="offset points", xytext=(5, 5))
ax.set_title('F1 Score vs. Training Time')
ax.set_xlabel('Training Time (s)')
ax.set_ylabel('F1 Score')
plt.tight_layout()
plt.savefig('f1_vs_time.png')
plt.show()
