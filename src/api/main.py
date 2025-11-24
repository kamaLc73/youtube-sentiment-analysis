from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from typing import List, Dict
import logging
import os
import sys
from pathlib import Path
import joblib
import numpy as np
import time

# Configuration simple du logging pour le cloud
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Modèles Pydantic pour la validation
class Comment(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)

class CommentBatch(BaseModel):
    comments: List[str] = Field(..., min_items=1, max_items=100)

class PredictionResult(BaseModel):
    text: str
    sentiment: str
    label: int
    confidence: float

class BatchPredictionResponse(BaseModel):
    predictions: List[PredictionResult]
    statistics: Dict[str, float]
    processing_time_ms: float

# Initialisation de l'application
app = FastAPI(
    title="YouTube Sentiment Analysis API",
    description="API pour analyser le sentiment des commentaires YouTube",
    version="1.0.0"
)

# Configuration CORS pour autoriser l'extension Chrome
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # En production, spécifier les origines exactes
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Variables globales pour le modèle
model = None
vectorizer = None

def load_model_and_vectorizer():
    """
    Charge le modèle et le vectoriseur au démarrage
    """
    global model, vectorizer
    
    try:
        model_path = Path("models/sentiment_model.joblib")
        vectorizer_path = Path("models/vectorizer.joblib")
        
        if not model_path.exists() or not vectorizer_path.exists():
            raise FileNotFoundError("Modèle ou vectoriseur introuvable")
        
        model = joblib.load(model_path)
        vectorizer = joblib.load(vectorizer_path)
        
        print("✅ Modèle et vectoriseur chargés avec succès")
    except Exception as e:
        print(f"❌ Erreur lors du chargement du modèle: {e}")
        raise

@app.on_event("startup")
async def startup_event():
    """
    Événement de démarrage : charge le modèle
    """
    load_model_and_vectorizer()

@app.get("/", response_class=HTMLResponse)
async def root():
    """
    Page d'accueil avec interface de test interactive
    """
    html_content = Path(__file__).parent / "index.html"
    return HTMLResponse(content=html_content.read_text(encoding='utf-8'))

@app.get("/health")
async def health_check():
    """
    Endpoint de santé pour vérifier l'état de l'API
    """
    logger.info("Health check requested")
    try:
        # Vérifier que le modèle est chargé
        if model is None or vectorizer is None:
            logger.warning("Health check failed: model or vectorizer not loaded")
            return {
                "status": "unhealthy",
                "model_loaded": False,
                "error": "Modèle non chargé"
            }
        
        # Test rapide de prédiction
        test_text = ["This is a test"]
        X = vectorizer.transform(test_text)
        _ = model.predict(X)
        
        logger.info("Health check passed: model and vectorizer are working")
        return {
            "status": "healthy",
            "model_loaded": True,
            "model_type": type(model).__name__,
            "vocabulary_size": len(vectorizer.vocabulary_)
        }
    except Exception as e:
        logger.error(f"Health check failed with error: {str(e)}")
        return {
            "status": "unhealthy",
            "model_loaded": False,
            "error": str(e)
        }

@app.post("/predict_batch", response_model=BatchPredictionResponse)
async def predict_batch(batch: CommentBatch):
    """
    Prédit le sentiment d'un batch de commentaires
    """
    start_time = time.time()
    logger.info(f"Batch prediction requested with {len(batch.comments)} comments")
    
    try:
        # Vérifier que le modèle est chargé
        if model is None or vectorizer is None:
            logger.error("Prediction failed: model or vectorizer not available")
            raise HTTPException(
                status_code=503, 
                detail="Modèle non disponible"
            )
        
        # Vérifier que le batch n'est pas vide
        if not batch.comments:
            logger.warning("Prediction failed: empty batch received")
            raise HTTPException(
                status_code=400, 
                detail="Le batch de commentaires est vide"
            )
        
        # Vectoriser les commentaires
        X = vectorizer.transform(batch.comments)
        
        # Prédictions
        predictions = model.predict(X)
        probabilities = model.predict_proba(X)
        
        # Créer les résultats
        results = []
        sentiment_counts = {-1: 0, 0: 0, 1: 0}
        
        for text, pred, proba in zip(batch.comments, predictions, probabilities):
            # Mapper le label à un nom de sentiment
            sentiment_map = {
                -1: "négatif",
                0: "neutre",
                1: "positif"
            }
            
            sentiment = sentiment_map.get(pred, "inconnu")
            confidence = float(np.max(proba))
            
            results.append(PredictionResult(
                text=text[:100] + "..." if len(text) > 100 else text,
                sentiment=sentiment,
                label=int(pred),
                confidence=confidence
            ))
            
            sentiment_counts[pred] += 1
        
        # Calculer les statistiques
        total = len(batch.comments)
        statistics = {
            "total_comments": total,
            "negative_count": sentiment_counts[-1],
            "neutral_count": sentiment_counts[0],
            "positive_count": sentiment_counts[1],
            "negative_percentage": (sentiment_counts[-1] / total) * 100,
            "neutral_percentage": (sentiment_counts[0] / total) * 100,
            "positive_percentage": (sentiment_counts[1] / total) * 100
        }
        
        # Temps de traitement
        processing_time = (time.time() - start_time) * 1000
        
        logger.info(f"Batch prediction completed successfully in {processing_time:.2f}ms. Results: {statistics}")
        return BatchPredictionResponse(
            predictions=results,
            statistics=statistics,
            processing_time_ms=processing_time
        )
    
    except HTTPException:
        raise
    except Exception as e:
        processing_time = (time.time() - start_time) * 1000
        logger.error(f"Batch prediction failed after {processing_time:.2f}ms with error: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Erreur lors de la prédiction: {str(e)}"
        )

if __name__ == "__main__":
    import uvicorn
    import os
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)