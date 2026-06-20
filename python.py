import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# Read training data
train_data = []

with open("train_data.txt", "r", encoding="utf-8") as file:
    for line in file:
        parts = line.strip().split(" ::: ")
        if len(parts) == 4:
            movie_id, title, genre, description = parts
            train_data.append([movie_id, title, genre, description])

train_df = pd.DataFrame(
    train_data,
    columns=["ID", "TITLE", "GENRE", "DESCRIPTION"]
)

# Build model
model = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english")),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Train model
model.fit(train_df["DESCRIPTION"], train_df["GENRE"])

# Read test data
test_data = []

with open("test_data.txt", "r", encoding="utf-8") as file:
    for line in file:
        parts = line.strip().split(" ::: ")
        if len(parts) == 3:
            movie_id, title, description = parts
            test_data.append([movie_id, title, description])

test_df = pd.DataFrame(
    test_data,
    columns=["ID", "TITLE", "DESCRIPTION"]
)

# Predict genres
predictions = model.predict(test_df["DESCRIPTION"])

# Display results
for title, genre in zip(test_df["TITLE"], predictions):
    print(f"{title} --> Predicted Genre: {genre}")