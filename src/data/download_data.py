import requests
import pandas as pd
import os
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.logger import get_module_logger

logger = get_module_logger("download")
from typing import Optional

def download_reddit_dataset(url: Optional[str] = None, output_path: Optional[str] = None, timeout: int = 30) -> Optional[pd.DataFrame]:
    """
    Télécharge le dataset Reddit Sentiment Analysis
    """
    # URL du dataset
    default_url = "https://raw.githubusercontent.com/Himanshu-1703/reddit-sentiment-analysis/refs/heads/main/data/reddit.csv"
    url = url or default_url

    # Default output to the project data/raw directory (repo-root).
    # If the script is run from elsewhere, we still place the file relative to this repo.
    repo_data_dir = Path(__file__).resolve().parents[2].joinpath("data", "raw")
    if output_path:
        candidate = Path(output_path)
        # If output_path looks like a file path (.csv), use it as the target file.
        if candidate.suffix.lower() == '.csv':
            output_path = candidate
            output_dir = candidate.parent
        else:
            output_dir = candidate
            output_path = candidate / 'reddit.csv'
    else:
        output_dir = repo_data_dir
        output_path = repo_data_dir / 'reddit.csv'

    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info("[DOWNLOAD] Downloading Reddit dataset...")
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        
        # Sauvegarder le fichier
        with open(output_path, 'wb') as f:
            f.write(response.content)
        
        logger.info(f"[SUCCESS] Dataset downloaded successfully: {output_path}")
        
        # Load and display statistics
        df = pd.read_csv(output_path)
        
        logger.info("\n[STATS] Dataset statistics:")
        logger.info(f"  - Total number of comments: {len(df)}")
        logger.info(f"  - Columns: {list(df.columns)}")
        logger.info(f"\n  Label distribution:")
        
        # Robust label column detection
        label_col = next((c for c in ["category", "label", "sentiment"] if c in df.columns), None)
        if label_col is not None:
            label_counts = df[label_col].value_counts().sort_index()
            for label, count in label_counts.items():
                sentiment = {-1: "Negative", 0: "Neutral", 1: "Positive"}.get(label, str(label))
                percentage = (count / len(df)) * 100
                logger.info(f"    {sentiment:10s} ({str(label):>2s}): {count:5d} ({percentage:5.2f}%)")
        else:
            logger.warning("  No obvious label column found (category/label/sentiment).")
        
        return df
        
    except requests.exceptions.RequestException as e:
        logger.error(f"[ERROR] Download error: {e}")
        return None
    except Exception as e:
        logger.exception(f"[ERROR] Unexpected error: {e}")
        return None

if __name__ == "__main__":
    df = download_reddit_dataset()
    
    if df is not None:
        logger.info("\n[SUCCESS] Dataset ready for processing!")
        logger.debug(f"\nFirst lines preview:\n{df.head()}")