import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import time
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, 
    f1_score, 
    classification_report, 
    confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.logger import get_module_logger

logger = get_module_logger("train")

class SentimentModelTrainer:
    """
    Classe pour entraîner et évaluer les modèles de sentiment
    """
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.vectorizer = None
        self.model = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
    
    def load_data(self, filepath="data/processed/reddit_clean.csv"):
        """
        Charge les données nettoyées
        """
        logger.info("[DOWNLOAD] Loading data...")
        df = pd.read_csv(filepath)
        logger.info(f"[SUCCESS] {len(df)} comments loaded")
        return df
    
    def split_data(self, df, test_size=0.2):
        """
        Split train/test reproductible
        """
        logger.info(f"\n[STATS] Data split (test_size={test_size})...")
        
        X = df['text'].values
        y = df['label'].values
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, 
            test_size=test_size, 
            random_state=self.random_state,
            stratify=y  # Garde la même distribution dans train et test
        )
        
        logger.info(f"   Train: {len(self.X_train)} | Test: {len(self.X_test)}")
        return self
    
    def create_vectorizer(self):
        """
        Crée et entraîne le vectoriseur TF-IDF optimisé
        """
        logger.info("\n[VECTORIZE] Creating TF-IDF vectorizer...")
        
        self.vectorizer = TfidfVectorizer(
            max_features=5000,        # Limite le vocabulaire
            ngram_range=(1, 2),       # Unigrammes et bigrammes
            min_df=2,                 # Ignore les mots très rares
            max_df=0.95,              # Ignore les mots très fréquents
            strip_accents='unicode',
            lowercase=True,
            token_pattern=r'\b\w+\b'
        )
        
        # Entraîner sur les données d'entraînement
        X_train_vec = self.vectorizer.fit_transform(self.X_train)
        X_test_vec = self.vectorizer.transform(self.X_test)
        
        logger.info(f"[SUCCESS] Vocabulary: {len(self.vectorizer.vocabulary_)} words")
        logger.info(f"   Shape train: {X_train_vec.shape}")
        
        return X_train_vec, X_test_vec
    
    def train_logistic_regression(self, X_train_vec, optimize=True):
        """
        Entraîne un modèle Logistic Regression
        """
        logger.info("\n[MODEL] Training Logistic Regression...")
        
        if optimize:
            logger.info("   Optimizing hyperparameters with GridSearch...")
            param_grid = {
                'C': [0.1, 1.0, 10.0],
                'penalty': ['l2'],
                'solver': ['lbfgs'],
                'max_iter': [200]
            }
            
            lr = LogisticRegression(random_state=self.random_state)
            grid = GridSearchCV(
                lr, param_grid, 
                cv=3, 
                scoring='f1_weighted',
                n_jobs=-1,
                verbose=1
            )
            grid.fit(X_train_vec, self.y_train)
            
            self.model = grid.best_estimator_
            logger.info(f"[SUCCESS] Best parameters: {grid.best_params_}")
        else:
            self.model = LogisticRegression(
                C=1.0,
                max_iter=200,
                random_state=self.random_state
            )
            self.model.fit(X_train_vec, self.y_train)
        
        return self
    
    def evaluate_model(self, X_test_vec, plot=True):
        """
        Évalue le modèle avec métriques détaillées
        """
        logger.info("\n[EVAL] Evaluating model...")
        
        # Prédictions
        y_pred = self.model.predict(X_test_vec)
        
        # Métriques globales
        accuracy = accuracy_score(self.y_test, y_pred)
        f1_weighted = f1_score(self.y_test, y_pred, average='weighted')
        f1_per_class = f1_score(self.y_test, y_pred, average=None)
        
        logger.info(f"\n[SUCCESS] Results:")
        logger.info(f"   Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        logger.info(f"   F1-Score (weighted): {f1_weighted:.4f}")
        
        # Rapport de classification détaillé
        logger.info("\n[STATS] Report by class:")
        target_names = ['Négatif (-1)', 'Neutre (0)', 'Positif (1)']
        logger.info('\n' + classification_report(self.y_test, y_pred, target_names=target_names))
        
        # Matrice de confusion
        cm = confusion_matrix(self.y_test, y_pred)
        
        if plot:
            self._plot_confusion_matrix(cm, target_names)
        
        # Test de performance (temps d'inférence)
        self._test_inference_speed(X_test_vec)
        
        # Vérifier les critères de performance
        self._check_performance_criteria(accuracy, f1_per_class)
        
        return accuracy, f1_weighted
    
    def _plot_confusion_matrix(self, cm, target_names):
        """
        Affiche la matrice de confusion
        """
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm, 
            annot=True, 
            fmt='d', 
            cmap='Blues',
            xticklabels=target_names,
            yticklabels=target_names
        )
        plt.title('Matrice de Confusion')
        plt.ylabel('Vrai Label')
        plt.xlabel('Label Prédit')
        plt.tight_layout()
        
        # Sauvegarder
        output_path = Path("logs/confusion_matrix.png")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        logger.info(f"\n[STATS] Confusion matrix saved: {output_path}")
        plt.close()
    
    def _test_inference_speed(self, X_test_vec):
        """
        Teste la vitesse d'inférence
        """
        logger.info("\n[TIME] Inference speed test:")
        
        # Batch de 50 commentaires
        batch_size = 50
        X_batch = X_test_vec[:batch_size]
        
        start = time.time()
        _ = self.model.predict(X_batch)
        elapsed = (time.time() - start) * 1000  # en ms
        
        logger.info(f"   Time for {batch_size} comments: {elapsed:.2f}ms")
        
        if elapsed < 100:
            logger.info("   [SUCCESS] Performance acceptable (< 100ms)")
        else:
            logger.warning("   [WARNING] Performance needs improvement (> 100ms)")
    
    def _check_performance_criteria(self, accuracy, f1_per_class):
        """
        Vérifie les critères de performance du projet
        """
        logger.info("\n[SUCCESS] Performance criteria verification:")
        
        # Accuracy minimale
        if accuracy >= 0.80:
            logger.info(f"   [OK] Accuracy: {accuracy:.4f} >= 0.80")
        else:
            logger.warning(f"   [FAIL] Accuracy: {accuracy:.4f} < 0.80 (requis)")
        
        # F1-score par classe
        all_good = True
        for i, f1 in enumerate(f1_per_class):
            sentiment = {0: "Négatif", 1: "Neutre", 2: "Positif"}[i]
            if f1 >= 0.75:
                logger.info(f"   [OK] F1-score {sentiment}: {f1:.4f} >= 0.75")
            else:
                logger.warning(f"   [FAIL] F1-score {sentiment}: {f1:.4f} < 0.75 (requis)")
                all_good = False
        
        return accuracy >= 0.80 and all_good
    
    def save_model(self, model_dir="models"):
        """
        Sauvegarde le modèle et le vectoriseur
        """
        model_dir = Path(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)
        
        # Sauvegarder le modèle
        model_path = model_dir / "sentiment_model.joblib"
        joblib.dump(self.model, model_path)
        logger.info(f"\n[SAVE] Model saved: {model_path}")
        
        # Sauvegarder le vectoriseur
        vectorizer_path = model_dir / "vectorizer.joblib"
        joblib.dump(self.vectorizer, vectorizer_path)
        logger.info(f"[SAVE] Vectoriseur sauvegardé: {vectorizer_path}")
        
        return model_path, vectorizer_path

def main():
    """
    Pipeline complet d'entraînement
    """
    logger.info("=" * 60)
    logger.info("[START] MODEL TRAINING")
    logger.info("=" * 60)
    
    # Initialiser le trainer
    trainer = SentimentModelTrainer(random_state=42)
    
    # Charger et préparer les données
    df = trainer.load_data()
    trainer.split_data(df, test_size=0.2)
    
    # Créer le vectoriseur TF-IDF
    X_train_vec, X_test_vec = trainer.create_vectorizer()
    
    # Entraîner le modèle
    trainer.train_logistic_regression(X_train_vec, optimize=True)
    
    # Évaluer
    accuracy, f1 = trainer.evaluate_model(X_test_vec, plot=True)
    
    # Sauvegarder
    trainer.save_model()
    
    logger.info("\n" + "=" * 60)
    logger.info("[SUCCESS] TRAINING COMPLETED SUCCESSFULLY!")
    logger.info("=" * 60)

if __name__ == "__main__":
    main()