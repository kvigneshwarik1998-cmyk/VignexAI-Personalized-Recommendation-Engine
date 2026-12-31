
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class ContentBasedRecommender:

    def __init__(self, items_path, interactions_path):

        self.items = pd.read_csv(items_path)
        self.interactions = pd.read_csv(interactions_path)

        # Required columns validation
        required_item_columns = [
            "item_id",
            "item_name",
            "description",
            "category"
        ]

        required_interaction_columns = [
            "user_id",
            "item_id",
            "action"
        ]

        for column in required_item_columns:
            if column not in self.items.columns:
                raise ValueError(f"Missing column in items.csv: {column}")

        for column in required_interaction_columns:
            if column not in self.interactions.columns:
                raise ValueError(
                    f"Missing column in interactions.csv: {column}"
                )

        # Convert IDs to integers
        self.items["item_id"] = self.items["item_id"].astype(int)
        self.interactions["user_id"] = (
            self.interactions["user_id"].astype(int)
        )
        self.interactions["item_id"] = (
            self.interactions["item_id"].astype(int)
        )

        # Action weights
        self.action_weights = {
            "view": 1,
            "click": 2,
            "like": 3,
            "purchase": 5
        }

        self.items["content"] = (
            self.items["category"].fillna("").astype(str)
            + " "
            + self.items["description"].fillna("").astype(str)
        )

        # TF-IDF model
        self.vectorizer = TfidfVectorizer(stop_words="english")

        self.tfidf_matrix = self.vectorizer.fit_transform(
            self.items["content"]
        )

        # Item similarity
        self.item_similarity = cosine_similarity(
            self.tfidf_matrix
        )

        # Item ID and index mapping
        self.item_index = {
            int(item_id): index
            for index, item_id in enumerate(self.items["item_id"])
        }

        self.user_ids = set(
            self.interactions["user_id"].unique()
        )

        # Build collaborative filtering model
        self._build_collaborative_model()

    # Build User-Item Matrix
    def _build_collaborative_model(self):

        self.interactions["weight"] = (
            self.interactions["action"]
            .map(self.action_weights)
            .fillna(0)
        )

        self.user_item_matrix = self.interactions.pivot_table(
            index="user_id",
            columns="item_id",
            values="weight",
            aggfunc="sum",
            fill_value=0
        )

        if len(self.user_item_matrix) > 0:
            self.user_similarity = cosine_similarity(
                self.user_item_matrix
            )
        else:
            self.user_similarity = []

    # Get all items
    def get_items(self):

        return self.items[
            ["item_id", "item_name", "category", "description"]
        ].to_dict(orient="records")

    # Content-Based Recommendation
    def recommend(self, user_id: int, limit: int = 5):

        user_history = self.interactions[
            self.interactions["user_id"] == user_id
        ]

        if user_history.empty:
            return []

        user_profile = None

        for _, interaction in user_history.iterrows():

            item_id = int(interaction["item_id"])

            if item_id not in self.item_index:
                continue

            item_position = self.item_index[item_id]

            weight = self.action_weights.get(
                interaction["action"], 0
            )

            item_vector = self.tfidf_matrix[item_position] * weight

            if user_profile is None:
                user_profile = item_vector
            else:
                user_profile = user_profile + item_vector

        if user_profile is None:
            return []

        scores = cosine_similarity(
            user_profile,
            self.tfidf_matrix
        ).flatten()

        interacted_items = set(
            user_history["item_id"].astype(int)
        )

        results = []

        for index in scores.argsort()[::-1]:

            item = self.items.iloc[index]
            item_id = int(item["item_id"])

            if item_id in interacted_items:
                continue

            results.append({
                "item_id": item_id,
                "item_name": item["item_name"],
                "category": item["category"],
                "score": round(float(scores[index]), 4)
            })

            if len(results) >= limit:
                break

        return results

    # Collaborative Filtering
    def recommend_collaborative(
        self,
        user_id: int,
        limit: int = 5
    ):

        if user_id not in self.user_item_matrix.index:
            return []

        user_position = list(
            self.user_item_matrix.index
        ).index(user_id)

        similarities = self.user_similarity[user_position]

        user_scores = self.user_item_matrix.values

        scores = similarities @ user_scores

        current_user_items = self.user_item_matrix.loc[user_id]

        interacted_items = set(
            current_user_items[current_user_items > 0].index
        )

        results = []

        for item_id, score in sorted(
            zip(self.user_item_matrix.columns, scores),
            key=lambda x: x[1],
            reverse=True
        ):

            item_id = int(item_id)

            if item_id in interacted_items:
                continue

            if item_id not in self.item_index:
                continue

            if score <= 0:
                continue

            item = self.items.iloc[
                self.item_index[item_id]
            ]

            results.append({
                "item_id": item_id,
                "item_name": item["item_name"],
                "category": item["category"],
                "score": round(float(score), 4)
            })

            if len(results) >= limit:
                break

        return results

    # Hybrid Recommendation
    def recommend_hybrid(
        self,
        user_id: int,
        limit: int = 5
    ):

        content_results = self.recommend(
            user_id,
            limit=20
        )

        collaborative_results = self.recommend_collaborative(
            user_id,
            limit=20
        )

        hybrid_scores = {}

        # Content-based score weight: 60%
        for item in content_results:

            item_id = item["item_id"]

            hybrid_scores[item_id] = (
                hybrid_scores.get(item_id, 0)
                + item["score"] * 0.6
            )

        # Collaborative score weight: 40%
        for item in collaborative_results:

            item_id = item["item_id"]

            hybrid_scores[item_id] = (
                hybrid_scores.get(item_id, 0)
                + item["score"] * 0.4
            )

        results = []

        for item_id, score in sorted(
            hybrid_scores.items(),
            key=lambda x: x[1],
            reverse=True
        ):

            if item_id not in self.item_index:
                continue

            item = self.items.iloc[
                self.item_index[item_id]
            ]

            results.append({
                "item_id": int(item_id),
                "item_name": item["item_name"],
                "category": item["category"],
                "score": round(float(score), 4),
                "reason": (
                    "Recommended based on your interests "
                    "and similar users' preferences"
                )
            })

            if len(results) >= limit:
                break

        return results

    # Recommendation Evaluation
    def evaluate_recommendations(
        self,
        user_id: int,
        limit: int = 5
    ):

        original_interactions = self.interactions.copy()

        try:

            # Find positive interactions
            positive_interactions = self.interactions[
                (self.interactions["user_id"] == user_id)
                &
                (
                    self.interactions["action"].isin(
                        ["like", "purchase"]
                    )
                )
            ]

            relevant_items = set(
                positive_interactions["item_id"].astype(int)
            )

            if not relevant_items:
                return {
                    "precision": 0,
                    "recall": 0,
                    "f1_score": 0
                }

            # Temporarily remove positive interactions
            self.interactions = self.interactions[
                ~(
                    (self.interactions["user_id"] == user_id)
                    &
                    (
                        self.interactions["action"].isin(
                            ["like", "purchase"]
                        )
                    )
                )
            ].copy()

            # Rebuild collaborative model
            self._build_collaborative_model()

            # Generate recommendations
            recommendations = self.recommend_hybrid(
                user_id,
                limit
            )

            recommended_items = set(
                item["item_id"]
                for item in recommendations
            )

            # Calculate evaluation metrics
            true_positives = len(
                recommended_items.intersection(relevant_items)
            )

            precision = (
                true_positives / len(recommended_items)
                if recommended_items else 0
            )

            recall = (
                true_positives / len(relevant_items)
                if relevant_items else 0
            )

            f1_score = (
                2 * precision * recall / (precision + recall)
                if (precision + recall) > 0 else 0
            )

            return {
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1_score": round(f1_score, 4)
            }

        finally:

            # Restore original interactions
            self.interactions = original_interactions

            self._build_collaborative_model()

    # Get Results
    def _get_results(self, scores, limit=5):

        results = []

        for index in scores.argsort()[::-1]:

            item = self.items.iloc[index]

            results.append({
                "item_id": int(item["item_id"]),
                "item_name": item["item_name"],
                "category": item["category"],
                "score": round(float(scores[index]), 4)
            })

            if len(results) >= limit:
                break

        return results
