
import os
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from torch.utils.data import DataLoader

from dataset import CsvDataset
from model import MLP


# 1. Basic setup

torch.manual_seed(42)
np.random.seed(42)

os.makedirs("data", exist_ok=True)
os.makedirs("output", exist_ok=True)


# 2. Load breast cancer dataset

data = load_breast_cancer()

X = data.data
y = data.target

X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# 3. Scale the features

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)


# 4. Save data as CSV

train_data = pd.DataFrame(X_train)
train_data["target"] = y_train
train_data.to_csv("data/train.csv", index=False)

val_data = pd.DataFrame(X_val)
val_data["target"] = y_val
val_data.to_csv("data/val.csv", index=False)


# 5. Create Dataset and DataLoader

train_dataset = CsvDataset("data/train.csv")
val_dataset = CsvDataset("data/val.csv")

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False
)


# 6. Create model

model = MLP(input_size=X_train.shape[1])

total_params = sum(
    p.numel() for p in model.parameters()
)

print("Params:", total_params)

criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)


# 7. Training and validation

epochs = 40
patience = 7

best_accuracy = 0
best_epoch = 0
counter = 0
best_weights = None

train_losses = []

for epoch in range(epochs):

    model.train()
    running_loss = 0

    for inputs, labels in train_loader:

        optimizer.zero_grad()

        outputs = model(inputs)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)

    train_loss = running_loss / len(train_dataset)
    train_losses.append(train_loss)

    # Validation

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for inputs, labels in val_loader:

            outputs = model(inputs)
            predictions = (torch.sigmoid(outputs) >= 0.5).float()

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    val_accuracy = correct / total

    print(
        f"Epoch [{epoch + 1}/{epochs}] "
        f"Loss: {train_loss:.4f} "
        f"Val Accuracy: {val_accuracy:.4f}"
    )

    # Save best model

    if val_accuracy > best_accuracy:

        best_accuracy = val_accuracy
        best_epoch = epoch + 1
        best_weights = copy.deepcopy(model.state_dict())

        torch.save(best_weights, "output/best_model.pth")

        counter = 0

    else:
        counter += 1

    # Early stopping

    if counter >= patience:
        print("Early stopping triggered!")
        break


print("\nBest val accuracy:", round(best_accuracy, 4))
print("Best epoch:", best_epoch)


# 8. Load saved model into a new model

new_model = MLP(input_size=X_train.shape[1])

new_model.load_state_dict(
    torch.load(
        "output/best_model.pth",
        map_location="cpu",
        weights_only=True
    )
)

new_model.eval()


# 9. Check reloaded model accuracy

correct = 0
total = 0

with torch.no_grad():

    for inputs, labels in val_loader:

        outputs = new_model(inputs)
        predictions = (torch.sigmoid(outputs) >= 0.5).float()

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

reloaded_accuracy = correct / total

print(
    "Reloaded model accuracy:",
    round(reloaded_accuracy, 4)
)

print(
    "Accuracy identical:",
    reloaded_accuracy == best_accuracy
)


# 10. Compare with Logistic Regression

logistic_model = LogisticRegression(max_iter=1000)

logistic_model.fit(X_train, y_train)

logistic_accuracy = logistic_model.score(X_val, y_val)

print(
    "Logistic Regression accuracy:",
    round(logistic_accuracy, 4)
)
