
import os
import time
import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
    pipeline
)

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score


# 1. Load dataset

df = pd.read_csv("../Task_3/data/feedback.csv")

label_names = ["negative", "neutral", "positive"]

label_to_id = {
    "negative": 0,
    "neutral": 1,
    "positive": 2
}

df["label_id"] = df["label"].map(label_to_id)

X = df["clean_text"] if "clean_text" in df.columns else df["text"]
y = df["label_id"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# 2. Load DistilBERT tokenizer

model_name = "distilbert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(model_name)

sentences = [
    "I love this product",
    "The service was very bad"
]

print("\nTokenizer Output")

tokens = tokenizer(
    sentences,
    padding=True,
    truncation=True
)

for i in range(len(sentences)):
    print("\nSentence:", sentences[i])
    print("Tokens:", tokenizer.convert_ids_to_tokens(tokens["input_ids"][i]))
    print("Input IDs:", tokens["input_ids"][i])
    print("Attention Mask:", tokens["attention_mask"][i])


# 3. Sentiment analysis pipeline

print("\nSentiment Analysis Pipeline")

sentiment = pipeline(
    "sentiment-analysis",
    model="distilbert/distilbert-base-uncased-finetuned-sst-2-english"
)

sentiment_sentences = [
    "I really love this product",
    "The customer service was terrible",
    "The product arrived yesterday"
]

for sentence in sentiment_sentences:
    print(sentence)
    print(sentiment(sentence))


# 4. NER pipeline

print("\nNER Pipeline")

ner = pipeline(
    "ner",
    model="dslim/bert-base-NER",
    aggregation_strategy="simple"
)

ner_sentences = [
    "Elon Musk works at Tesla",
    "Google is located in California",
    "Barack Obama was born in Hawaii"
]

for sentence in ner_sentences:
    print(sentence)
    print(ner(sentence))


# 5. Create PyTorch Dataset

class FeedbackDataset(Dataset):

    def __init__(self, texts, labels, tokenizer):
        self.encodings = tokenizer(
            list(texts),
            truncation=True,
            max_length=64
        )
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        item = {
            key: torch.tensor(value[index])
            for key, value in self.encodings.items()
        }

        item["labels"] = torch.tensor(
            int(self.labels[index]),
            dtype=torch.long
        )

        return item


train_dataset = FeedbackDataset(
    X_train, y_train, tokenizer
)

test_dataset = FeedbackDataset(
    X_test, y_test, tokenizer
)


# 6. Load classification model

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=3,
    id2label={
        0: "negative",
        1: "neutral",
        2: "positive"
    },
    label2id=label_to_id
)


# 7. Calculate accuracy and F1

def compute_metrics(eval_pred):

    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=1)

    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1": f1_score(
            labels,
            predictions,
            average="macro"
        )
    }


# 8. Training arguments

training_args = TrainingArguments(
    output_dir="output/checkpoints",
    num_train_epochs=2,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    report_to="none"
)


# 9. Trainer API

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    tokenizer=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer),
    compute_metrics=compute_metrics
)


# 10. Fine-tune model

print("\nStarting DistilBERT training...")

start_time = time.time()

trainer.train()

transformer_training_time = time.time() - start_time

print("Training time:", round(transformer_training_time, 2), "seconds")


# 11. Evaluate transformer

transformer_results = trainer.evaluate()

transformer_accuracy = transformer_results["eval_accuracy"]
transformer_f1 = transformer_results["eval_f1"]

print("\nDistilBERT Results")
print("Accuracy:", round(transformer_accuracy, 4))
print("Macro F1:", round(transformer_f1, 4))


# 12. Save model and tokenizer

os.makedirs("output/distilbert_model", exist_ok=True)

trainer.save_model("output/distilbert_model")
tokenizer.save_pretrained("output/distilbert_model")

print("Model saved successfully!")


# 13. Measure transformer inference time

start_time = time.time()

transformer_predictions = trainer.predict(test_dataset).predictions
transformer_predictions = np.argmax(transformer_predictions, axis=1)

transformer_inference_time = (
    time.time() - start_time
) / len(X_test)


# 14. TF-IDF baseline comparison

vectorizer = TfidfVectorizer()

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

tfidf_model = LogisticRegression(max_iter=1000)

start_time = time.time()

tfidf_model.fit(X_train_tfidf, y_train)

tfidf_training_time = time.time() - start_time

start_time = time.time()

tfidf_predictions = tfidf_model.predict(X_test_tfidf)

tfidf_inference_time = (
    time.time() - start_time
) / len(X_test)

tfidf_accuracy = accuracy_score(
    y_test, tfidf_predictions
)

tfidf_f1 = f1_score(
    y_test,
    tfidf_predictions,
    average="macro"
)


# 15. Comparison table

comparison = pd.DataFrame({
    "Model": ["TF-IDF", "DistilBERT"],
    "Accuracy": [tfidf_accuracy, transformer_accuracy],
    "Macro F1": [tfidf_f1, transformer_f1],
    "Training Time (seconds)": [
        tfidf_training_time,
        transformer_training_time
    ],
    "Inference Time (seconds/sample)": [
        tfidf_inference_time,
        transformer_inference_time
    ]
})

print("\nModel Comparison")
print(comparison.to_string(index=False))

os.makedirs("output", exist_ok=True)

comparison.to_csv(
    "output/comparison.txt",
    sep="\t",
    index=False
)

print("\nComparison saved successfully!")
