
import pandas as pd
import torch
import torch.nn as nn
import random
import mlflow

from pathlib import Path
from app.two_tower import TwoTowerNetwork


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "interactions.csv"
MODEL_PATH = BASE_DIR / "app" / "two_tower_model.pth"
DATABASE_PATH = BASE_DIR / "mlflow.db"


# MLflow configuration
mlflow_tracking_uri = f"sqlite:///{DATABASE_PATH.as_posix()}"

mlflow.set_tracking_uri(mlflow_tracking_uri)
mlflow.set_experiment("VignexAI-Recommendation")


# Load interaction data
data = pd.read_csv(DATA_PATH)

users = sorted(data["user_id"].unique())
items = sorted(data["item_id"].unique())

user_map = {user: i for i, user in enumerate(users)}
item_map = {item: i for i, item in enumerate(items)}


# Prepare positive interaction pairs
positive_pairs = [
    (user_map[row.user_id], item_map[row.item_id])
    for row in data.itertuples()
]


# Generate negative interaction pairs
all_pairs = set(positive_pairs)
negative_pairs = []

for user_id in range(len(users)):
    for item_id in range(len(items)):
        if (user_id, item_id) not in all_pairs:
            negative_pairs.append((user_id, item_id))


random.seed(42)
random.shuffle(negative_pairs)


# Prepare training data
training_pairs = positive_pairs + negative_pairs

labels = (
    [1.0] * len(positive_pairs)
    + [0.0] * len(negative_pairs)
)

user_tensor = torch.tensor(
    [pair[0] for pair in training_pairs],
    dtype=torch.long
)

item_tensor = torch.tensor(
    [pair[1] for pair in training_pairs],
    dtype=torch.long
)

label_tensor = torch.tensor(
    labels,
    dtype=torch.float32
)


# Train model and track experiment using MLflow
with mlflow.start_run():

    embedding_dim = 16
    epochs = 200
    learning_rate = 0.01

    # Log training parameters
    mlflow.log_params({
        "embedding_dim": embedding_dim,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "num_users": len(users),
        "num_items": len(items),
        "training_samples": len(training_pairs)
    })

    # Initialize Two-Tower model
    model = TwoTowerNetwork(
        len(users),
        len(items),
        embedding_dim=embedding_dim
    )

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    # Training loop
    for epoch in range(epochs):

        optimizer.zero_grad()

        predictions = model(user_tensor, item_tensor)

        loss = criterion(predictions, label_tensor)

        loss.backward()

        optimizer.step()

        if (epoch + 1) % 50 == 0:
            print(
                f"Epoch {epoch + 1}, "
                f"Loss: {loss.item():.4f}"
            )

    # Log final training loss
    mlflow.log_metric(
        "training_loss",
        loss.item()
    )

    # Save trained model
    torch.save({
        "model_state_dict": model.state_dict(),
        "user_map": user_map,
        "item_map": item_map
    }, MODEL_PATH)

    # Save model artifact in MLflow
    mlflow.log_artifact(str(MODEL_PATH))

    print("\nTwo-Tower Model Training Completed!")
    print("Model saved successfully!")
    print("MLflow experiment tracking completed!")
