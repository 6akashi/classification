##
# imports
import pandas as pd
from finnews_sentiment.features.preprocess import preprocess_text
##
# Load dataset
df = pd.read_csv("../data/data.csv")

##
# Preprocess text
df["Sentence"].map(preprocess_text)
print(df["Sentence"].head(5))

##
# X and y

X = df["Sentence"]
y = df["Sentiment"]

print("X size: ")
print(X.info())
print("\nY size: ")
print(y.info())
print("\nSentence: ")
print(X.head(3))
print("\nSentiment: ")
print(y.head(3))
## Train/Test Split
#
from sklearn.model_selection import train_test_split, GroupShuffleSplit

groups = pd.factorize(X)[0]

spliter = GroupShuffleSplit(n_splits = 1, test_size = 0.2, random_state = 42)

train_idx, test_idx = next(spliter.split(X, y, groups))

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

print(X_train.shape, X_test.shape)
print(y_train.shape, y_test.shape)
print(len(set(X_train) & set(X_test)))
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y,
#     test_size = 0.2,
#     random_state = 42,
#     stratify = y
# )

print("Shapes: ")
print(X_train.shape)
print(X_test.shape)
print(y_train.shape)
print(y_test.shape)
# classes percentages
print("percentages of classes in train")
print(y_train.value_counts(normalize=True) * 100)
print("percentages of classes in test")
print(y_test.value_counts(normalize=True) * 100)
##
# Text vectorizing
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer()

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("Shapes: ")
print(X_train_tfidf.shape)
print(X_test_tfidf.shape)

### Improved model by class weight
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
balanced_model = LogisticRegression(class_weight="balanced")

balanced_model.fit(X_train_tfidf, y_train)

y_pred_balanced = balanced_model.predict(X_test_tfidf)

print(classification_report(y_test, y_pred_balanced))
### Experiment 2 — TF-IDF with Bigrams

**Configuration:**
- Vectorizer: TfidfVectorizer
- Classifier: LogisticRegression(class_weight="balanced")

**Results:**
- Accuracy: 0.74
- Macro F1: 0.70
- Negative F1: 0.58

**Conclusion:**

Adding balance improve model performance. Macro F1 increase from 0.54 to 0.70 compared with the baseline model.

The balanced unigram model the best experiment at this moment.
### Improved model by Ngrams
## Change TF-IDF vectorizer
ngram_vectorizer = TfidfVectorizer(ngram_range=(1, 2))
X_train_tfidf_ngram = ngram_vectorizer.fit_transform(X_train)
X_test_tfidf_ngram = ngram_vectorizer.transform(X_test)

print("Shapes: ")
print(X_train_tfidf_ngram.shape)
print(X_test_tfidf_ngram.shape)
## Train balanced ngram model
balanced_ngram_model = LogisticRegression(class_weight="balanced")

balanced_ngram_model.fit(X_train_tfidf_ngram, y_train)

y_pred_balanced_ngram = balanced_ngram_model.predict(X_test_tfidf_ngram)

print(classification_report(y_test, y_pred_balanced_ngram))
### Experiment 2 — TF-IDF with Bigrams

**Configuration:**
- Vectorizer: TfidfVectorizer(ngram_range=(1, 2))
- Classifier: LogisticRegression(class_weight="balanced")

**Results:**
- Accuracy: 0.73
- Macro F1: 0.69
- Negative F1: 0.55

**Conclusion:**

Adding bigrams did not improve model performance. Macro F1 decreased from 0.70 to 0.69 compared with the balanced unigram model.

The balanced unigram model remains the best experiment.

### Change model
# Linear SVM
from sklearn.svm import LinearSVC

svm_model = LinearSVC(class_weight="balanced")

svm_model.fit(X_train_tfidf, y_train)
y_pred_svm = svm_model.predict(X_test_tfidf)

print(classification_report(y_test, y_pred_svm))
### Experiment 3 — Linear SVM

**Configuration:**
- Vectorizer: TF-IDF (Unigrams)
- Classifier: LinearSVC(class_weight="balanced")

**Results:**
- Accuracy: 0.74
- Macro F1: 0.70
- Negative F1: 0.53
- Neutral F1: 0.81
- Positive F1: 0.75

**Conclusion:**

Linear SVM did not outperform the balanced Logistic Regression model.

It performed better on the positive class but worse on the negative class.

### Hyperparameter Tuning
low_c_regression = LogisticRegression(C = 0.1, class_weight = "balanced")
high_c_regression = LogisticRegression(C=10.0, class_weight = "balanced")

low_c_regression.fit(X_train_tfidf, y_train)
high_c_regression.fit(X_train_tfidf, y_train)

y_pred_low_c = low_c_regression.predict(X_test_tfidf)
y_pred_high_c = high_c_regression.predict(X_test_tfidf)

print("Low c: ")
print(classification_report(y_test, y_pred_low_c))
print("High c: ")
print(classification_report(y_test, y_pred_high_c))
### Experiment 3 — Hyperparameter Tuning

**Configuration:**
- Vectorizer: TF-IDF (Unigrams)
- Classifier: LogisticRegression(C=0.1/10.0, class_weight="balanced")

Model with C=0.1 worse than C=10.0

**Results:**
- Accuracy: 0.74
- Macro F1: 0.70
- Negative F1: 0.56
- Neutral F1: 0.80
- Positive F1: 0.75

**Conclusion:**

Regression with C=10.0 did not outperform the balanced Logistic Regression model.
