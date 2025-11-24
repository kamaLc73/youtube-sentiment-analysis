import pandas as pd
import re
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.logger import get_module_logger

logger = get_module_logger("preprocess")
import numpy as np

class TextPreprocessor:
    """
    Classe pour le nettoyage et la préparation des textes
    """
    
    @staticmethod
    def clean_text(text):
        """
        Nettoie un texte en supprimant URLs, mentions, caractères spéciaux
        """
        if pd.isna(text):
            return ""
        
        text = str(text).lower()
        
        # Supprimer les URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Supprimer les mentions (@username)
        text = re.sub(r'@\w+', '', text)
        
        # Supprimer les hashtags mais garder le texte
        text = re.sub(r'#(\w+)', r'\1', text)
        
        # Supprimer les caractères spéciaux mais garder les espaces et ponctuation de base
        text = re.sub(r'[^\w\s.,!?]', '', text)
        
        # Supprimer les espaces multiples
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    @staticmethod
    def remove_short_texts(df, min_length=3):
        """
        Supprime les textes trop courts
        """
        df = df[df['text'].str.len() >= min_length].copy()
        return df
    
    @staticmethod
    def analyze_data(df):
        """
        Analyse exploratoire des données
        """
        logger.info("\n[STATS] Exploratory data analysis")
        logger.info("=" * 60)
        
        # Distribution des classes
        logger.info("\n1. Class distribution:")
        label_counts = df['label'].value_counts().sort_index()
        for label, count in label_counts.items():
            sentiment = {-1: "Negative", 0: "Neutral", 1: "Positive"}.get(label, "Unknown")
            percentage = (count / len(df)) * 100
            logger.info(f"   {sentiment:10s}: {count:5d} ({percentage:5.2f}%)")
        
        # Text length statistics
        logger.info("\n2. Text length statistics:")
        df['text_length'] = df['text'].str.len()
        logger.info(f"   Average length: {df['text_length'].mean():.2f} characters")
        logger.info(f"   Median length: {df['text_length'].median():.2f} characters")
        logger.info(f"   Min: {df['text_length'].min()} | Max: {df['text_length'].max()}")
        
        # Examples by class
        logger.info("\n3. Sample texts by sentiment:")
        for label in sorted(df['label'].unique()):
            sentiment = {-1: "Negative", 0: "Neutral", 1: "Positive"}.get(label, "Unknown")
            example = df[df['label'] == label].iloc[0]['text']
            logger.info(f"\n   {sentiment}:")
            logger.info(f"   '{example[:100]}...'")
        
        return df

def preprocess_dataset():
    """
    Pipeline complet de prétraitement
    """
    # Charger les données brutes
    input_path = Path("data/raw/reddit.csv")
    output_path = Path("data/processed/reddit_clean.csv")
    
    logger.info("[DOWNLOAD] Loading raw data...")
    df = pd.read_csv(input_path)
    
    logger.info(f"[SUCCESS] {len(df)} commentaires chargés")
    
    # Renommer la colonne 'category' en 'label'
    if 'category' in df.columns:
        df = df.rename(columns={'category': 'label'})
    
    # Nettoyer les textes
    logger.info("\n[CLEAN] Cleaning texts...")
    preprocessor = TextPreprocessor()
    df['text'] = df['clean_comment'].apply(preprocessor.clean_text)
    
    # Supprimer les lignes avec textes vides
    initial_count = len(df)
    df = df[df['text'].str.strip() != '']
    df = preprocessor.remove_short_texts(df, min_length=3)
    removed = initial_count - len(df)
    logger.info(f"   Removed {removed} empty or too short texts")    # Keep only necessary columns
    df = df[['text', 'label']].copy()
    
    # Analyse exploratoire
    df = preprocessor.analyze_data(df)
    
    # Vérifier le déséquilibre des classes
    class_distribution = df['label'].value_counts(normalize=True)
    max_ratio = class_distribution.max() / class_distribution.min()
    
    if max_ratio > 3:
            logger.warning(f"\n[WARNING] Imbalance detected (ratio: {max_ratio:.2f})")
            logger.warning("   Considérez un rééchantillonnage ou des poids de classe")
    
    # Sauvegarder les données nettoyées
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    
    logger.info(f"\n[SUCCESS] Cleaned data saved: {output_path}")
    logger.info(f"   Final number of comments: {len(df)}")
    
    return df

if __name__ == "__main__":
    df = preprocess_dataset()