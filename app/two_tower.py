
import torch
import torch.nn as nn
import torch.nn.functional as F


class TwoTowerNetwork(nn.Module):

    def __init__(self, num_users, num_items, embedding_dim=16):
        super().__init__()

        # User Tower
        self.user_embedding = nn.Embedding(
            num_users, embedding_dim
        )

        self.user_tower = nn.Sequential(
            nn.Linear(embedding_dim, 32),
            nn.ReLU(),
            nn.Linear(32, embedding_dim)
        )

        # Item Tower
        self.item_embedding = nn.Embedding(
            num_items, embedding_dim
        )

        self.item_tower = nn.Sequential(
            nn.Linear(embedding_dim, 32),
            nn.ReLU(),
            nn.Linear(32, embedding_dim)
        )

    def forward(self, user_ids, item_ids):

        user_vector = self.user_embedding(user_ids)
        item_vector = self.item_embedding(item_ids)

        user_output = self.user_tower(user_vector)
        item_output = self.item_tower(item_vector)

        # Calculate similarity score
        score = F.cosine_similarity(
            user_output,
            item_output,
            dim=1
        )

        return score
