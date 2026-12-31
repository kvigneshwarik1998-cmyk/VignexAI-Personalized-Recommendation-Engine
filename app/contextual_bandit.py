
import numpy as np


class ContextualBandit:

    def __init__(self, num_items, learning_rate=0.1):
        self.num_items = num_items
        self.learning_rate = learning_rate

        # Initialize item rewards
        self.weights = np.zeros(num_items)

    def recommend(self, context):
        scores = self.weights + context

        recommended_item = int(np.argmax(scores))

        return recommended_item, float(scores[recommended_item])

    def update(self, item_id, reward):
        error = reward - self.weights[item_id]

        self.weights[item_id] += self.learning_rate * error

    def get_rewards(self):
        return self.weights.tolist()
