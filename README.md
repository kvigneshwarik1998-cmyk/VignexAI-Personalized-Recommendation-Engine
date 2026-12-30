# AI-Powered Personalized Recommendation Engine

A beginner-friendly starter project using FastAPI, Python, pandas and Scikit-learn.
The first version provides content-based personalized recommendations from item descriptions
and user interaction history. Later stages can add collaborative filtering, hybrid ranking,
PyTorch/two-tower models, Kafka, Redis and MLflow.

## 1. Setup in VS Code

Open this folder in VS Code. Open Terminal (Terminal > New Terminal), then run:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

If PowerShell blocks activation, run:
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`
and activate again.

## 2. Run the API

```powershell
uvicorn app.main:app --reload
```

Open:
- http://127.0.0.1:8000
- http://127.0.0.1:8000/docs

## 3. Try it

- `GET /items` lists the sample catalog.
- `GET /recommend/1` returns recommendations for user 1.
- `GET /recommend/2` returns recommendations for user 2.

The sample data is generic so the engine is not locked to a particular industry.
Replace `data/items.csv` and `data/interactions.csv` with your chosen catalog and interaction data.

## Project roadmap

1. Make the starter API work.
2. Add collaborative filtering.
3. Combine algorithms using hybrid ranking.
4. Add neural filtering and a two-tower model with PyTorch.
5. Add Kafka for interaction events and Redis for caching.
6. Track experiments and model versions with MLflow.
7. Add contextual-bandit learning and scheduled retraining.
