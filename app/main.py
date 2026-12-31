
from pathlib import Path
import os
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import redis

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.recommender import ContentBasedRecommender
from app.contextual_bandit import ContextualBandit
from app.database import initialize_database, get_connection
from app.kafka_service import send_interaction_event


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

ITEMS_PATH = BASE_DIR / "data" / "items.csv"
INTERACTIONS_PATH = BASE_DIR / "data" / "interactions.csv"
TWO_TOWER_PATH = BASE_DIR / "app" / "two_tower_model.pth"
MLFLOW_DATABASE_PATH = BASE_DIR / "mlflow.db"

MLFLOW_TRACKING_URI = (
    f"sqlite:///{MLFLOW_DATABASE_PATH.as_posix()}"
)

MLFLOW_EXPERIMENT_NAME = "VignexAI-Recommendation"


# ==========================================
# FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="AI-Powered Personalized Recommendation Engine",
    description="AI-powered personalized recommendation system.",
    version="0.8.0",
)


@app.on_event("startup")
def startup_event():
    initialize_database()


# ==========================================
# CORS
# ==========================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==========================================
# REDIS CONNECTION
# ==========================================

REDIS_URL = os.getenv(
    "REDIS_URL",
    "redis://localhost:6379/0"
)

redis_client = redis.Redis.from_url(
    REDIS_URL,
    decode_responses=True,
    socket_connect_timeout=5,
    socket_timeout=5
)

CACHE_EXPIRY = 300


def get_cached_result(cache_key):
    try:
        cached_data = redis_client.get(cache_key)

        if cached_data:
            return json.loads(cached_data)

    except redis.exceptions.RedisError:
        pass

    return None


def save_cached_result(cache_key, result):
    try:
        redis_client.setex(
            cache_key,
            CACHE_EXPIRY,
            json.dumps(result)
        )

    except redis.exceptions.RedisError:
        pass


def clear_user_cache(user_id):
    try:
        pattern = f"recommendation:{user_id}:*"

        for key in redis_client.scan_iter(match=pattern):
            redis_client.delete(key)

    except redis.exceptions.RedisError:
        pass


def clear_all_recommendation_cache():
    try:
        for key in redis_client.scan_iter(
            match="recommendation:*"
        ):
            redis_client.delete(key)

    except redis.exceptions.RedisError:
        pass


# ==========================================
# CONTENT-BASED RECOMMENDER
# ==========================================

recommender = ContentBasedRecommender(
    ITEMS_PATH,
    INTERACTIONS_PATH
)


# ==========================================
# NEURAL COLLABORATIVE RECOMMENDER
# LAZY LOADING
# ==========================================

neural_recommender = None


def get_neural_recommender():

    global neural_recommender

    if neural_recommender is None:

        from app.neural_recommender import (
            NeuralCollaborativeRecommender
        )

        neural_recommender = NeuralCollaborativeRecommender(
            INTERACTIONS_PATH,
            ITEMS_PATH
        )

    return neural_recommender


# ==========================================
# SHARED DATA
# ==========================================

two_tower_items = pd.read_csv(ITEMS_PATH)

two_tower_interactions = pd.read_csv(
    INTERACTIONS_PATH
)

bandit_items = two_tower_items.reset_index(
    drop=True
)

bandit_interactions = two_tower_interactions.copy()


# ==========================================
# TWO-TOWER LAZY LOADING
# ==========================================

two_tower_model = None
two_tower_user_map = None
two_tower_item_map = None


def load_two_tower_model():

    global two_tower_model
    global two_tower_user_map
    global two_tower_item_map

    if two_tower_model is None:

        import torch

        from app.two_tower import TwoTowerNetwork

        checkpoint = torch.load(
            TWO_TOWER_PATH,
            map_location="cpu",
            weights_only=False
        )

        two_tower_user_map = checkpoint["user_map"]
        two_tower_item_map = checkpoint["item_map"]

        two_tower_model = TwoTowerNetwork(
            len(two_tower_user_map),
            len(two_tower_item_map)
        )

        two_tower_model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        two_tower_model.eval()

    return two_tower_model


# ==========================================
# CONTEXTUAL BANDIT
# ==========================================

bandit_item_map = {
    int(row.item_id): index
    for index, row in bandit_items.iterrows()
}

contextual_bandit = ContextualBandit(
    num_items=len(bandit_items)
)


# ==========================================
# HOME
# ==========================================

@app.get("/")
def home():

    return {
        "message": "Recommendation Engine API is running",
        "version": "0.8.0",
        "docs": "/docs",
        "available_endpoints": [
            "/items",
            "/recommend/{user_id}",
            "/recommend-collaborative/{user_id}",
            "/recommend-hybrid/{user_id}",
            "/recommend-neural/{user_id}",
            "/recommend-two-tower/{user_id}",
            "/recommend-bandit/{user_id}",
            "/bandit-feedback/{user_id}/{item_id}",
            "/evaluate/{user_id}",
            "/retrain-two-tower",
            "/redis-status",
            "/database-status",
            "/track-interaction/{user_id}/{item_id}",
            "/mlflow-status"
        ]
    }


# ==========================================
# REDIS STATUS
# ==========================================

@app.get("/redis-status")
def redis_status():

    try:

        redis_client.ping()

        return {
            "redis": "connected",
            "message": "Redis server is running successfully"
        }

    except redis.exceptions.RedisError:

        return {
            "redis": "disconnected",
            "message": "Redis server is unavailable"
        }


# ==========================================
# POSTGRESQL STATUS
# ==========================================

@app.get("/database-status")
def database_status():

    try:

        connection = get_connection()
        cursor = connection.cursor()

        cursor.execute("SELECT COUNT(*) FROM items")
        items_count = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM interactions")
        interactions_count = cursor.fetchone()[0]

        cursor.close()
        connection.close()

        return {
            "database": "connected",
            "items_count": items_count,
            "interactions_count": interactions_count,
            "message": "PostgreSQL database is working successfully"
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# ==========================================
# MLFLOW STATUS
# AUTO CREATE EXPERIMENT
# ==========================================

@app.get("/mlflow-status")
def mlflow_status():

    try:

        from mlflow.tracking import MlflowClient

        client = MlflowClient(
            tracking_uri=MLFLOW_TRACKING_URI
        )

        experiment = client.get_experiment_by_name(
            MLFLOW_EXPERIMENT_NAME
        )

        if experiment is None:

            experiment_id = client.create_experiment(
                MLFLOW_EXPERIMENT_NAME
            )

            experiment = client.get_experiment(
                experiment_id
            )

        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=["start_time DESC"],
            max_results=1
        )

        if not runs:

            return {
                "mlflow": "connected",
                "experiment": experiment.name,
                "experiment_id": experiment.experiment_id,
                "latest_run": "no runs found",
                "status": "ready"
            }

        latest_run = runs[0]

        return {
            "mlflow": "connected",
            "experiment": experiment.name,
            "experiment_id": experiment.experiment_id,
            "latest_run": latest_run.info.run_name,
            "training_loss": latest_run.data.metrics.get(
                "training_loss"
            ),
            "status": latest_run.info.status
        }

    except Exception as e:

        return {
            "mlflow": "error",
            "message": str(e)
        }


# ==========================================
# GET ALL ITEMS
# ==========================================

@app.get("/items")
def get_items():

    return recommender.get_items()


# ==========================================
# CONTENT-BASED RECOMMENDATION
# ==========================================

@app.get("/recommend/{user_id}")
def recommend_items(user_id: int, limit: int = 5):

    if user_id not in recommender.user_ids:
        raise HTTPException(
            status_code=404,
            detail="User not found"
        )

    if limit < 1 or limit > 20:
        raise HTTPException(
            status_code=400,
            detail="limit must be between 1 and 20"
        )

    cache_key = f"recommendation:{user_id}:content:{limit}"

    cached_result = get_cached_result(cache_key)

    if cached_result is not None:
        return cached_result

    recommendations = recommender.recommend(
        user_id,
        limit
    )

    result = {
        "user_id": user_id,
        "recommendations": recommendations,
        "method": "content-based filtering"
    }

    save_cached_result(cache_key, result)

    return result


# ==========================================
# COLLABORATIVE FILTERING
# ==========================================

@app.get("/recommend-collaborative/{user_id}")
def recommend_collaborative(user_id: int, limit: int = 5):

    if user_id not in recommender.user_ids:
        raise HTTPException(
            status_code=404,
            detail="User not found"
        )

    if limit < 1 or limit > 20:
        raise HTTPException(
            status_code=400,
            detail="limit must be between 1 and 20"
        )

    cache_key = f"recommendation:{user_id}:collaborative:{limit}"

    cached_result = get_cached_result(cache_key)

    if cached_result is not None:
        return cached_result

    recommendations = recommender.recommend_collaborative(
        user_id,
        limit
    )

    result = {
        "user_id": user_id,
        "recommendations": recommendations,
        "method": "collaborative filtering"
    }

    save_cached_result(cache_key, result)

    return result


# ==========================================
# HYBRID RECOMMENDATION
# ==========================================

@app.get("/recommend-hybrid/{user_id}")
def recommend_hybrid(user_id: int, limit: int = 5):

    if user_id not in recommender.user_ids:
        raise HTTPException(
            status_code=404,
            detail="User not found"
        )

    if limit < 1 or limit > 20:
        raise HTTPException(
            status_code=400,
            detail="limit must be between 1 and 20"
        )

    cache_key = f"recommendation:{user_id}:hybrid:{limit}"

    cached_result = get_cached_result(cache_key)

    if cached_result is not None:
        return cached_result

    recommendations = recommender.recommend_hybrid(
        user_id,
        limit
    )

    result = {
        "user_id": user_id,
        "recommendations": recommendations,
        "method": "hybrid filtering"
    }

    save_cached_result(cache_key, result)

    return result


# ==========================================
# NEURAL COLLABORATIVE FILTERING
# ==========================================

@app.get("/recommend-neural/{user_id}")
def recommend_neural(user_id: int, limit: int = 5):

    if user_id not in recommender.user_ids:
        raise HTTPException(
            status_code=404,
            detail="User not found"
        )

    if limit < 1 or limit > 20:
        raise HTTPException(
            status_code=400,
            detail="limit must be between 1 and 20"
        )

    cache_key = f"recommendation:{user_id}:neural:{limit}"

    cached_result = get_cached_result(cache_key)

    if cached_result is not None:
        return cached_result

    model = get_neural_recommender()

    recommendations = model.recommend(
        user_id,
        limit
    )

    result = {
        "user_id": user_id,
        "recommendations": recommendations,
        "method": "neural collaborative filtering"
    }

    save_cached_result(cache_key, result)

    return result


# ==========================================
# TWO-TOWER RECOMMENDATION
# ==========================================

@app.get("/recommend-two-tower/{user_id}")
def recommend_two_tower(user_id: int, limit: int = 5):

    if limit < 1 or limit > 20:
        raise HTTPException(
            status_code=400,
            detail="limit must be between 1 and 20"
        )

    model = load_two_tower_model()

    if user_id not in two_tower_user_map:
        raise HTTPException(
            status_code=404,
            detail="User not found"
        )

    cache_key = f"recommendation:{user_id}:two-tower:{limit}"

    cached_result = get_cached_result(cache_key)

    if cached_result is not None:
        return cached_result

    import torch

    user_index = two_tower_user_map[user_id]

    interacted_items = set(
        two_tower_interactions[
            two_tower_interactions["user_id"] == user_id
        ]["item_id"]
    )

    candidate_items = [
        (item_id, item_index)
        for item_id, item_index in two_tower_item_map.items()
        if item_id not in interacted_items
    ]

    if not candidate_items:

        result = {
            "user_id": user_id,
            "recommendations": [],
            "method": "two-tower neural network"
        }

        save_cached_result(cache_key, result)

        return result

    user_tensor = torch.tensor(
        [user_index] * len(candidate_items),
        dtype=torch.long
    )

    item_tensor = torch.tensor(
        [item_index for _, item_index in candidate_items],
        dtype=torch.long
    )

    with torch.no_grad():

        scores = model(
            user_tensor,
            item_tensor
        )

    results = []

    for i, (item_id, _) in enumerate(candidate_items):

        matching_item = two_tower_items[
            two_tower_items["item_id"] == item_id
        ]

        if matching_item.empty:
            continue

        item = matching_item.iloc[0]

        results.append({
            "item_id": int(item_id),
            "item_name": item["item_name"],
            "category": item["category"],
            "score": round(scores[i].item(), 4),
            "reason": "Recommended using Two-Tower neural network"
        })

    results.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    result = {
        "user_id": user_id,
        "recommendations": results[:limit],
        "method": "two-tower neural network"
    }

    save_cached_result(cache_key, result)

    return result


# ==========================================
# CONTEXTUAL BANDIT
# ==========================================

@app.get("/recommend-bandit/{user_id}")
def recommend_bandit(user_id: int, limit: int = 5):

    if user_id not in recommender.user_ids:
        raise HTTPException(
            status_code=404,
            detail="User not found"
        )

    if limit < 1 or limit > 20:
        raise HTTPException(
            status_code=400,
            detail="limit must be between 1 and 20"
        )

    cache_key = f"recommendation:{user_id}:bandit:{limit}"

    cached_result = get_cached_result(cache_key)

    if cached_result is not None:
        return cached_result

    user_history = bandit_interactions[
        bandit_interactions["user_id"] == user_id
    ]

    interacted_items = set(user_history["item_id"])

    history_items = bandit_items[
        bandit_items["item_id"].isin(interacted_items)
    ]

    preferred_categories = set(
        history_items["category"]
    )

    context = np.zeros(len(bandit_items))

    for index, item in bandit_items.iterrows():

        if item["category"] in preferred_categories:
            context[index] = 0.1

    results = []
    working_context = context.copy()

    for _ in range(len(bandit_items)):

        item_index, score = contextual_bandit.recommend(
            working_context
        )

        item = bandit_items.iloc[item_index]

        item_id = int(item["item_id"])

        working_context[item_index] = -1000000

        if item_id in interacted_items:
            continue

        results.append({
            "item_id": item_id,
            "item_name": item["item_name"],
            "category": item["category"],
            "score": round(score, 4),
            "reason": "Recommended using Contextual Bandit"
        })

        if len(results) >= limit:
            break

    result = {
        "user_id": user_id,
        "recommendations": results,
        "method": "contextual bandit"
    }

    save_cached_result(cache_key, result)

    return result


# ==========================================
# CONTEXTUAL BANDIT FEEDBACK
# ==========================================

@app.post("/bandit-feedback/{user_id}/{item_id}")
def bandit_feedback(
    user_id: int,
    item_id: int,
    reward: float
):

    global bandit_interactions
    global two_tower_interactions

    if user_id not in recommender.user_ids:
        raise HTTPException(
            status_code=404,
            detail="User not found"
        )

    if item_id not in bandit_item_map:
        raise HTTPException(
            status_code=404,
            detail="Item not found"
        )

    if reward < 0 or reward > 1:
        raise HTTPException(
            status_code=400,
            detail="Reward must be between 0 and 1"
        )

    item_index = bandit_item_map[item_id]

    contextual_bandit.update(
        item_index,
        reward
    )

    if reward >= 0.5:

        existing = bandit_interactions[
            (bandit_interactions["user_id"] == user_id) &
            (bandit_interactions["item_id"] == item_id)
        ]

        if existing.empty:

            new_interaction = pd.DataFrame([{
                "user_id": user_id,
                "item_id": item_id,
                "action": "like"
            }])

            bandit_interactions = pd.concat(
                [bandit_interactions, new_interaction],
                ignore_index=True
            )

            bandit_interactions.to_csv(
                INTERACTIONS_PATH,
                index=False
            )

            two_tower_interactions = pd.concat(
                [two_tower_interactions, new_interaction],
                ignore_index=True
            )

    clear_user_cache(user_id)

    return {
        "message": "Bandit feedback saved successfully",
        "user_id": user_id,
        "item_id": item_id,
        "reward": reward,
        "updated_reward_weights": contextual_bandit.get_rewards()
    }


# ==========================================
# EVALUATION
# ==========================================

@app.get("/evaluate/{user_id}")
def evaluate_recommendations(user_id: int, limit: int = 5):

    if user_id not in recommender.user_ids:
        raise HTTPException(
            status_code=404,
            detail="User not found"
        )

    if limit < 1 or limit > 20:
        raise HTTPException(
            status_code=400,
            detail="limit must be between 1 and 20"
        )

    cache_key = f"recommendation:{user_id}:evaluation:{limit}"

    cached_result = get_cached_result(cache_key)

    if cached_result is not None:
        return cached_result

    evaluation = recommender.evaluate_recommendations(
        user_id,
        limit
    )

    result = {
        "user_id": user_id,
        "evaluation": evaluation,
        "method": "hybrid recommendation evaluation"
    }

    save_cached_result(cache_key, result)

    return result


# ==========================================
# TWO-TOWER RETRAINING
# ==========================================

@app.post("/retrain-two-tower")
def retrain_two_tower():

    global two_tower_model
    global two_tower_user_map
    global two_tower_item_map

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "app.train_two_tower"
        ],
        cwd=str(BASE_DIR),
        capture_output=True,
        text=True
    )

    if result.returncode != 0:

        raise HTTPException(
            status_code=500,
            detail={
                "message": "Model retraining failed",
                "error": result.stderr
            }
        )

    two_tower_model = None
    two_tower_user_map = None
    two_tower_item_map = None

    load_two_tower_model()

    clear_all_recommendation_cache()

    return {
        "message": "Two-Tower model retrained successfully",
        "training_output": result.stdout
    }


# ==========================================
# KAFKA INTERACTION TRACKING
# ==========================================

@app.post("/track-interaction/{user_id}/{item_id}")
def track_interaction(
    user_id: int,
    item_id: int,
    action: str = "view"
):

    event = {
        "user_id": user_id,
        "item_id": item_id,
        "action": action
    }

    try:

        send_interaction_event(event)

        return {
            "status": "success",
            "message": "Interaction sent to Kafka successfully",
            "event": event
        }

    except Exception as e:

        raise HTTPException(
            status_code=503,
            detail=f"Kafka error: {str(e)}"
        )
