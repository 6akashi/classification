##
# Load dataset
import pandas as pd
df = pd.read_csv("../data/data.csv")

##
# Dataset's size
print("Dataset's size")
print(df.shape)
# Dataset's type
print("\nDataset's type")
print(df.dtypes)
#Dataset info
print("\nDataset info:")
print(df.info())
##
# Check NaNs
print("NaN at Sentence")
print(df["Sentence"].isna().sum())
print("NaN at Sentiment")
print(df["Sentiment"].isna().sum())
##
# Classes percentage
print("\nClasses percentage")
print(df["Sentiment"].value_counts(normalize=True) * 100)
##
# Text length Analyzing
df["text_len"] = df["Sentence"].str.len()
print("Sentiments mean text length:")
print(df.groupby("Sentiment")["text_len"].mean())
print("\nSentiments median text length:")
print(df.groupby("Sentiment")["text_len"].median())
print("\nSentence's text length less than 30:")
short_sentence = df["text_len"] < 30
print(df[short_sentence])
# Sentence less than 30 group by sentiment
short_sentence_count = df[short_sentence].groupby("Sentiment")["text_len"].count()
print(short_sentence_count)

# Percentage short sentences
sentence_count = df.groupby("Sentiment")["Sentence"].count()
short_sentence_perc = (short_sentence_count/sentence_count) * 100
print("\nPercentage short sentences")
print(short_sentence_perc)

##
# Random sentence each sentiment
print("Random negative sentence:")
print(df[df["Sentiment"] == "negative"].sample(3))
print("\nRandom positive sentence:")
print(df[df["Sentiment"] == "positive"].sample(3))
print("\nRandom neutral sentence:")
print(df[df["Sentiment"] == "neutral"].sample(3))

## Initial EDA Conclusions

# The dataset is imbalanced: neutral samples account for approximately 54% of all records.
#
# Approximately 1.4% of all sentences contain fewer than 30 characters. Short sentences are more common in the positive class (2.43% of positive samples).
#
# We should not remove these short sentences yet because they may contain valuable financial information for the model.
#
# The dataset also contains 520 repeated sentence occurrences and 6 fully duplicated rows. Some identical sentences have different sentiment labels.
#
# I will investigate these data quality issues before training the model.


##
#

from finnews_sentiment.features.preprocess import preprocess_text
print(preprocess_text("   GHFH    DHf"))

##
#
#Empty rows

print(df[df["Sentence"] == ""])
print(df[df["Sentence"].str.fullmatch(r"\s*")])
print(df[df["Sentence"].isna()])

##
# Duplicated rows
print("task 1")
print(df.duplicated().sum())
print("task 2")
print(df["Sentence"].duplicated().sum())
##
# COnflicts rows
conflicts = df.groupby("Sentence")["Sentiment"].nunique()
conflicts = conflicts[conflicts > 1]

conflict_rows = df[df["Sentence"].isin(conflicts.index)]

print(conflict_rows.head(10))
print(conflicts.index)
example = conflicts.index[0]

print(df[df["Sentence"] == example].to_string(index=False))
print(df[df["Sentence"] == example]["Sentiment"].value_counts())


##
#
sentiment_mapping = {
    "negative": 0,
    "neutral": 1,
    "positive": 2
}

df["sentiment_id"] = df["Sentiment"].map(sentiment_mapping)
print(df.head(10))
print("NaN count")
print(df["sentiment_id"].isna().sum())

conflict_rows.groupby("Sentence")["Sentiment"].apply(
    lambda x: " + ".join(sorted(x.unique()))
).value_counts()

##
# Testing function of preprocess on real data
for sentence in df["Sentence"].head(5):
    print(f"Before preprocess: {sentence}")
    print(f"After preprocess: {preprocess_text(sentence)}")
    print("-"*50)
