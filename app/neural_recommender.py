
import pandas as pd

from scipy.sparse import hstack
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import OneHotEncoder


class NeuralCollaborativeRecommender:

    def __init__(self, interactions_path, items_path):

        self.interactions = pd.read_csv(interactions_path)
        self.items = pd.read_csv(items_path)

        self.action_weights = {
            "view": 1,
            "click": 2,
            "like": 3,
            "purchase": 5,
        }

        self.interactions["rating"] = (
            self.interactions["action"]
            .map(self.action_weights)
            .fillna(1)
        )

        self.user_encoder = OneHotEncoder(handle_unknown="ignore")
        self.item_encoder = OneHotEncoder(handle_unknown="ignore")

        self.user_encoder.fit(
            self.interactions[["user_id"]]
        )

        self.item_encoder.fit(
            self.interactions[["item_id"]]
        )

        self.model = MLPRegressor(
            hidden_layer_sizes=(32, 16),
            activation="relu",
            solver="adam",
            max_iter=500,
            random_state=42,
        )

        self._train_model()

        self.user_ids = set(
            self.interactions["user_id"].unique()
        )

    def _train_model(self):

        users = self.user_encoder.transform(
            self.interactions[["user_id"]]
        )

        items = self.item_encoder.transform(
            self.interactions[["item_id"]]
        )

        training_data = hstack([users, items])

        ratings = self.interactions["rating"]

        self.model.fit(training_data, ratings)

    def recommend(self, user_id, limit=5):

        if user_id not in self.user_ids:
            return []

        interacted_items = set(
            self.interactions[
                self.interactions["user_id"] == user_id
            ]["item_id"]
        )

        candidates = self.items[
            ~self.items["item_id"].isin(interacted_items)
        ].copy()

        if candidates.empty:
            return []

        user_values = pd.DataFrame({
            "user_id": [user_id] * len(candidates)
        })

        item_values = candidates[["item_id"]]

        user_features = self.user_encoder.transform(user_values)
        item_features = self.item_encoder.transform(item_values)

        prediction_data = hstack([
            user_features,
            item_features
        ])

        scores = self.model.predict(prediction_data)

        candidates["score"] = scores

        candidates = candidates.sort_values(
            by="score",
            ascending=False
        ).head(limit)

        results = []

        for _, item in candidates.iterrows():

            results.append({
                "item_id": int(item["item_id"]),
                "item_name": item["item_name"],
                "category": item["category"],
                "score": round(float(item["score"]), 4),
                "reason": "Recommended using neural collaborative filtering",
            })

        return results
