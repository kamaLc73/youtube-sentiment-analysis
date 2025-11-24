# YouTube Sentiment Analysis (TP3 MLOps)

This project demonstrates a full MLOps pipeline for analyzing sentiment of YouTube comments using TF-IDF + Logistic Regression, exposing an API with FastAPI, and providing a Chrome extension interface.

## Structure
- `data/` - raw and processed datasets
- `models/` - saved model artifacts
- `src/` - source code organized by `data`, `models`, `api`, `utils`
- `chrome-extension/` - chromium extension assets
- `tests/` - unit tests

## Quickstart
1. Create a venv and activate it
   - Windows: `venv\Scripts\activate`
2. Install dependencies
   - `pip install -r requirements.txt`
3. Prepare your data in `data/raw/` with columns: `comment` and `label` (values: `positive`, `negative`)
4. Train model
   - `python -m src.models.train --data data/raw/sample_comments.csv --output models/model.joblib`
5. Start API
   - `uvicorn src.api.main:app --reload --port 8000`
   - Or using Docker (if Docker installed):
     - Build: `docker build -t youtube-sentiment-analysis .`
     - Run: `docker run -p 8000:8000 youtube-sentiment-analysis`
          - Run: `docker run -p 8000:8000 youtube-sentiment-analysis`
          - Or use docker-compose:
             - `docker compose up --build`
6. Open Chrome extension or call API:
   - POST /predict with JSON `{ "comments": ["I love this video"] }`

## Phases
- Data ingestion & preprocessing
- Model training & evaluation
- API + deployment
- Chrome extension UI
- CI / testing

See `src/` for a sample implementation and `tests/` for basic tests.

## API usage

Use the API endpoint to send a batch of comments and receive predictions. Example using curl:

```bash
curl -X POST "http://localhost:8000/predict" -H "Content-Type: application/json" -d "{ \"comments\": [\"I love it\", \"I hate it\"] }"
```

Response:

```json
{
   "predictions": [
      {"label": "positive", "score": 0.98},
      {"label": "negative", "score": 0.87}
   ]
}
```

## Notes & next steps
- Update `data/raw/sample_comments.csv` with a more comprehensive dataset for better performance.
- Use `src/models/train.py` to change model, parameters, or features.
- Add CI config to run tests and linting automatically.

## Logging

- This repository uses a central logging configuration implemented in `src/utils/logger.py`.
- Default behavior:
   - Logs are written to console (JSON by default) and to `logs/app.log` with rotation.
   - Environment variables to control logging:
      - `LOG_LEVEL` (default: INFO)
      - `LOG_JSON` (default: 1): set to 0 or "false" to use plain text formatting
      - `LOG_FILE` (default: logs/app.log) to change the log file location

Example:

```powershell
set LOG_LEVEL=DEBUG
set LOG_JSON=0
py -m src.models.train_model
```
---
