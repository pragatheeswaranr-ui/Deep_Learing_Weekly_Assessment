
import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay

import gensim.downloader as api


# 1. Create folders

os.makedirs("data", exist_ok=True)
os.makedirs("output", exist_ok=True)


# 2. Create a small labelled feedback dataset

positive = [
    "I love the excellent service",
    "The product is amazing and useful",
    "Very happy with the quality",
    "Great experience and fast delivery",
    "The support team was helpful",
    "I am satisfied with the service",
    "Wonderful product and good price",
    "Excellent customer experience",
    "The app works perfectly",
    "Very good service and quality",
    "I would recommend this product",
    "Really pleased with my purchase"
]

negative = [
    "I hate this terrible service",
    "The product is very bad",
    "Very unhappy with the quality",
    "Delivery was slow and poor",
    "The support team was useless",
    "I am disappointed with the service",
    "Terrible product and high price",
    "Very bad customer experience",
    "The app does not work",
    "Poor service and quality",
    "I would not recommend this product",
    "Really unhappy with my purchase"
]

neutral = [
    "I received the product today",
    "The service is available now",
    "The product has standard quality",
    "Delivery was completed yesterday",
    "The support team answered my question",
    "I used the service this morning",
    "The product has a normal price",
    "This is my customer feedback",
    "The app has three main features",
    "The service is available online",
    "I purchased this product recently",
    "The order status was updated"
]

subjects = [
    "phone", "laptop", "application", "website",
    "service", "delivery", "product", "account",
    "order", "support"
]

texts = []
labels = []

for category, templates in [
    ("positive", positive),
    ("negative", negative),
    ("neutral", neutral)
]:
    for i, template in enumerate(templates):
        for subject in subjects:
            texts.append(template + " " + subject)
            labels.append(category)

df = pd.DataFrame({
    "text": texts,
    "label": labels
})

df.to_csv("data/feedback.csv", index=False)

print("Total texts:", len(df))
print(df["label"].value_counts())


# 3. Clean text and tokenize

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    words = text.split()
    return " ".join(words)


df["clean_text"] = df["text"].apply(clean_text)

X = df["clean_text"]
y = df["label"]


# 4. Split dataset

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# 5. TF-IDF and Logistic Regression

vectorizer = TfidfVectorizer()

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

model = LogisticRegression(max_iter=1000)

model.fit(X_train_tfidf, y_train)

predictions = model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, predictions)
macro_f1 = f1_score(y_test, predictions, average="macro")

print("\nTF-IDF Results")
print("Accuracy:", round(accuracy, 4))
print("Macro F1:", round(macro_f1, 4))


# 6. Confusion matrix

labels_order = ["negative", "neutral", "positive"]

cm = confusion_matrix(
    y_test,
    predictions,
    labels=labels_order
)

print("\nConfusion Matrix:")
print(cm)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=labels_order
)

display.plot(cmap="Blues")
plt.title("TF-IDF Confusion Matrix")
plt.tight_layout()
plt.savefig("output/confusion_matrix.png", dpi=300)
plt.show()
plt.close()


# 7. Print 10 important words for each class

feature_names = vectorizer.get_feature_names_out()

print("\nTop 10 Important Words")

for i, category in enumerate(model.classes_):
    top_indices = np.argsort(model.coef_[i])[-10:][::-1]

    print("\n", category.upper())

    for index in top_indices:
        print(feature_names[index])


# 8. Load pretrained GloVe vectors

print("\nLoading GloVe vectors...")

glove = api.load("glove-wiki-gigaword-50")


# 9. Find nearest words

for word in ["good", "bad"]:
    print("\nWords similar to:", word)

    for similar_word, score in glove.most_similar(word, topn=5):
        print(similar_word, round(score, 3))


# 10. Word analogy

result = glove.most_similar(
    positive=["king", "woman"],
    negative=["man"],
    topn=1
)

print("\nKing - Man + Woman =", result[0][0])


# 11. Create sentence vectors

def sentence_vector(sentence):
    words = sentence.split()

    vectors = [
        glove[word]
        for word in words
        if word in glove
    ]

    if len(vectors) == 0:
        return np.zeros(50)

    return np.mean(vectors, axis=0)


X_train_glove = np.array([
    sentence_vector(text) for text in X_train
])

X_test_glove = np.array([
    sentence_vector(text) for text in X_test
])


# 12. Train classifier using sentence vectors

glove_model = LogisticRegression(max_iter=1000)

glove_model.fit(X_train_glove, y_train)

glove_predictions = glove_model.predict(X_test_glove)

glove_accuracy = accuracy_score(y_test, glove_predictions)
glove_f1 = f1_score(
    y_test,
    glove_predictions,
    average="macro"
)


# 13. Compare both models

print("\nModel Comparison")

print(
    "TF-IDF Accuracy:",
    round(accuracy, 4)
)

print(
    "TF-IDF Macro F1:",
    round(macro_f1, 4)
)

print(
    "GloVe Accuracy:",
    round(glove_accuracy, 4)
)

print(
    "GloVe Macro F1:",
    round(glove_f1, 4)
)


# 14. Save results

with open("output/results.txt", "w") as file:

    file.write("TF-IDF Accuracy: " + str(round(accuracy, 4)) + "\n")
    file.write("TF-IDF Macro F1: " + str(round(macro_f1, 4)) + "\n")

    file.write("GloVe Accuracy: " + str(round(glove_accuracy, 4)) + "\n")
    file.write("GloVe Macro F1: " + str(round(glove_f1, 4)) + "\n")

print("\nResults saved in output/results.txt")
