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
# from sklearn.model_selection import train_test_split
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y,
#     test_size = 0.2,
#     random_state = 42,
#     stratify = y
# )
#
# print("Shapes: ")
# print(X_train.shape)
# print(X_test.shape)
# print(y_train.shape)
# print(y_test.shape)
# # classes percentages
# print("percentages of classes in train")
# print(y_train.value_counts(normalize=True) * 100)
# print("percentages of classes in test")
# print(y_test.value_counts(normalize=True) * 100)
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
##
# Text vectorizing
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer()

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("Shapes: ")
print(X_train_tfidf.shape)
print(X_test_tfidf.shape)
##
# Logistic Regression
from sklearn.linear_model import LogisticRegression

model = LogisticRegression()

model.fit(X_train_tfidf, y_train)

##
# Inference
y_pred = model.predict(X_test_tfidf)
print("10 predictions: ")
print(y_pred[:10])
print("10 real")
print(y_test[:10])


##
# Evaluation
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

print("Accuracy:")
print(accuracy_score(y_test, y_pred))
print("Classification Report")
print(classification_report(y_test, y_pred))
cm = confusion_matrix(y_test, y_pred, labels=["negative", "neutral", "positive"])
print("Confusion Matrix")
print(cm)
##
# The model performs poorly on the negative class. This might be caused by class imbalance or duplicate
# samples in the dataset.

#However, the model performs reasonably well on the other two classes.

#We could potentially improve the results by addressing duplicate samples and class imbalance.

## Baseline Results

**Dataset:** Financial Sentiment Analysis

**Vectorization:** TF-IDF

**Classifier:** Logistic Regression

**Train samples:** 4673

**Test samples:** 1169

**Features:** 10099

### Metrics

| Metric | Score |
|---|---:|
| Accuracy | 0.73 |
| Macro F1 | 0.62 |
| Weighted F1 | 0.70 |
| Negative F1 | 0.33 |
| Neutral F1 | 0.81 |
| Positive F1 | 0.71 |

### Observations

- The model performs poorly on the negative class.
- The model tends to classify negative and positive samples as neutral.
- Class imbalance may affect model performance.
- Duplicate samples and conflicting labels require further investigation.

**Status:** Baseline completed.
