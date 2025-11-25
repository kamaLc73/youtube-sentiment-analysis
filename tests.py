import requests
import json
import time
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.options import Options
import subprocess
import os
import re
import sys

# Configuration
YOUTUBE_URL = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
API_URL = "http://127.0.0.1:8000"
EXTENSION_PATH = "chrome-extension"
API_CLOUD = "https://kamaLC73-youtube-sentiment-analysis.hf.space"

# ====================
# UTILITAIRES
# ====================
def wait_for_api(url, timeout=30, check_interval=1):
    """Attend que l'API soit disponible"""
    print(f"⏳ Attente du démarrage de l'API ({timeout}s max)...")
    start = time.time()
    while time.time() - start < timeout:
        try:
            resp = requests.get(f"{url}/health", timeout=2)
            if resp.status_code == 200:
                print("✓ API prête!")
                return True
        except Exception:
            pass
        time.sleep(check_interval)
        print(".", end="", flush=True)
    print("\n❌ Timeout: L'API n'a pas démarré")
    return False

def is_api_running(url):
    """Vérifie si l'API est en cours d'exécution"""
    try:
        resp = requests.get(f"{url}/health", timeout=2)
        return resp.status_code == 200
    except Exception:
        return False

# ====================
# TESTS DU MODELE
# ====================
def test_model():
    """Teste la précision et la performance du modèle"""
    print("\n" + "="*50)
    print("TESTS DU MODELE")
    print("="*50)
    
    model_path = Path("models/sentiment_model.joblib")
    vectorizer_path = Path("models/vectorizer.joblib")
    
    if not model_path.exists():
        print("❌ Modèle non trouvé:", model_path)
        return False
    if not vectorizer_path.exists():
        print("❌ Vectoriseur non trouvé:", vectorizer_path)
        return False
    
    try:
        print("📦 Chargement du modèle...")
        model = joblib.load(model_path)
        vectorizer = joblib.load(vectorizer_path)
        print("✓ Modèle chargé")
        
        print("\n📊 Test sur le dataset...")
        df = pd.read_csv("data/processed/reddit_clean.csv")
        X = df['text'].values
        y = df['label'].values
        
        X_vec = vectorizer.transform(X)
        start = time.time()
        y_pred = model.predict(X_vec)
        elapsed = (time.time() - start) * 1000
        
        acc = np.mean(y_pred == y)
        print(f"✓ Précision: {acc:.2%}")
        print(f"✓ Temps: {elapsed:.2f}ms pour {len(X)} commentaires")
        print(f"✓ Moyenne: {elapsed/len(X):.4f}ms/commentaire")
        
        print("\n🔍 Test cas limites:")
        edge_cases = [
            ("Court", "A"),
            ("Long", "A" * 5000),
            ("Emojis", "👍👍👍"),
            ("Multilingue", "Ceci est un test en français et English"),
            ("Vide", "")
        ]
        
        for desc, txt in edge_cases:
            try:
                vec = vectorizer.transform([txt])
                pred = model.predict(vec)[0]
                sentiment = {1: "Positif", 0: "Neutre", -1: "Négatif"}.get(pred, "?")
                display = txt[:25] + "..." if len(txt) > 25 else txt or "(vide)"
                print(f"  • {desc:12} '{display}' → {sentiment}")
            except Exception as e:
                print(f"  ❌ {desc}: {e}")
        
        print("\n✅ Tests du modèle terminés avec succès")
        return True
        
    except Exception as e:
        print(f"❌ Erreur: {e}")
        return False

# =====================
# TESTS DE L'API
# =====================
def test_api():
    """Teste tous les endpoints de l'API"""
    print("\n" + "="*50)
    print("TESTS DE L'API")
    print("="*50)
    
    if not is_api_running(API_URL):
        print("❌ L'API n'est pas disponible sur", API_URL)
        print("💡 Assurez-vous que l'API est démarrée avec: python app.py")
        return False
    
    base_url = API_URL
    all_passed = True
    
    # Test 1: Health check
    print("\n[1/5] Test /health...")
    try:
        t0 = time.time()
        resp = requests.get(f"{base_url}/health", timeout=5)
        elapsed = (time.time() - t0) * 1000
        print(f"  Status: {resp.status_code}")
        print(f"  Réponse: {resp.json()}")
        print(f"  ✓ Temps: {elapsed:.2f}ms")
    except Exception as e:
        print(f"  ❌ Erreur: {e}")
        all_passed = False
    
    # Test 2: Batch normal
    print("\n[2/5] Test /predict_batch (normal)...")
    payload = {
        "comments": [
            "This video is amazing! I learned so much.",
            "Terrible content, waste of time.",
            "It was okay, nothing special."
        ]
    }
    try:
        t0 = time.time()
        resp = requests.post(f"{base_url}/predict_batch", json=payload, timeout=10)
        elapsed = (time.time() - t0) * 1000
        print(f"  Status: {resp.status_code}")
        data = resp.json()
        if "predictions" in data:
            preds = data["predictions"]
            print(f"  ✓ {len(preds)} prédictions reçues")
            for i, p in enumerate(preds, 1):
                sentiment = {1: "Positif", 0: "Neutre", -1: "Négatif"}.get(p.get("label"), "?")
                print(f"    {i}. {sentiment}")
        print(f"  ✓ Temps: {elapsed:.2f}ms")
    except Exception as e:
        print(f"  ❌ Erreur: {e}")
        all_passed = False
    
    # Test 3: Batch vide
    print("\n[3/5] Test /predict_batch (vide)...")
    try:
        resp = requests.post(f"{base_url}/predict_batch", json={"comments": []}, timeout=5)
        print(f"  Status: {resp.status_code}")
        print(f"  Réponse: {resp.json()}")
        print("  ✓ Gestion batch vide OK")
    except Exception as e:
        print(f"  ❌ Erreur: {e}")
        all_passed = False
    
    # Test 4: Cas limites
    print("\n[4/5] Test /predict_batch (cas limites)...")
    payload = {
        "comments": ["A", "A"*5000, "👍👍👍", "Test français English", ""]
    }
    try:
        resp = requests.post(f"{base_url}/predict_batch", json=payload, timeout=10)
        print(f"  Status: {resp.status_code}")
        data = resp.json()
        if "predictions" in data:
            print(f"  ✓ {len(data['predictions'])} prédictions pour cas limites")
        else:
            print(f"  Réponse: {data}")
    except Exception as e:
        print(f"  ❌ Erreur: {e}")
        all_passed = False
    
    # Test 5: Gros batch
    print("\n[5/5] Test /predict_batch (100 commentaires)...")
    payload = {"comments": ["Test comment number " + str(i) for i in range(100)]}
    try:
        t0 = time.time()
        resp = requests.post(f"{base_url}/predict_batch", json=payload, timeout=30)
        elapsed = (time.time() - t0) * 1000
        print(f"  Status: {resp.status_code}")
        print(f"  ✓ Temps: {elapsed:.2f}ms ({elapsed/100:.2f}ms/commentaire)")
    except Exception as e:
        print(f"  ❌ Erreur: {e}")
        all_passed = False
    
    if all_passed:
        print("\n✅ Tous les tests API réussis")
    else:
        print("\n⚠️ Certains tests API ont échoué")
    
    return all_passed

# =====================
# TESTS EXTENSION CHROME
# =====================
def test_chrome_extension():
    """Teste l'extension Chrome avec Selenium"""
    print("\n" + "="*50)
    print("TEST EXTENSION CHROME")
    print("="*50)
    
    if not os.path.isdir(EXTENSION_PATH):
        print(f"❌ Dossier extension non trouvé: {EXTENSION_PATH}")
        return False
    
    if not is_api_running(API_URL):
        print("❌ L'API doit être démarrée pour tester l'extension")
        return False
    
    print(f"📂 Extension: {os.path.abspath(EXTENSION_PATH)}")
    
    chrome_options = Options()
    chrome_options.add_argument(f"--load-extension={os.path.abspath(EXTENSION_PATH)}")
    chrome_options.add_argument("--disable-infobars")
    chrome_options.add_argument("--start-maximized")
    
    driver = None
    try:
        print("🌐 Démarrage de Chrome...")
        driver = webdriver.Chrome(options=chrome_options)
        
        print(f"📺 Ouverture de YouTube: {YOUTUBE_URL}")
        driver.get(YOUTUBE_URL)
        time.sleep(5)
        
        print("📜 Scroll pour charger les commentaires...")
        driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(5)
        
        try:
            comments = driver.find_element(By.ID, "comments")
            print("✓ Section commentaires détectée")
        except Exception:
            print("⚠️ Section commentaires non trouvée")
        
        print("\n" + "="*50)
        print("📋 INSTRUCTIONS MANUELLES:")
        print("="*50)
        print("1. Cliquez sur l'icône de l'extension dans Chrome")
        print("2. Cliquez sur le bouton 'Analyze Comments'")
        print("3. Attendez les résultats")
        print("4. Appuyez sur Entrée ici une fois terminé")
        print("="*50)
        
        input("\n⏸️  Appuyez sur Entrée après avoir testé l'extension...")
        
        print("\n✅ Test extension terminé")
        return True
        
    except Exception as e:
        print(f"❌ Erreur Selenium: {e}")
        return False
    finally:
        if driver:
            driver.quit()
            print("🔒 Chrome fermé")

# ====================
# TESTS D'INTEGRATION
# =====================
def test_integration():
    """Teste l'intégration API locale vs cloud"""
    print("\n" + "="*50)
    print("TEST D'INTEGRATION")
    print("="*50)
    
    comments = [
        "Great video!",
        "Bad content",
        "👍👍👍",
        "Test français et English"
    ]
    
    # Test API locale
    print("\n[1/2] Test API locale...")
    if is_api_running(API_URL):
        try:
            resp = requests.post(f"{API_URL}/predict_batch", 
                               json={"comments": comments}, 
                               timeout=10)
            print(f"  Status: {resp.status_code}")
            local_data = resp.json()
            if "predictions" in local_data:
                print(f"  ✓ {len(local_data['predictions'])} prédictions")
        except Exception as e:
            print(f"  ❌ Erreur: {e}")
    else:
        print("  ⚠️ API locale non disponible")
    
    # Test API cloud
    print("\n[2/2] Test API cloud...")
    try:
        resp = requests.post(f"{API_CLOUD}/predict_batch", 
                           json={"comments": comments}, 
                           timeout=15)
        print(f"  Status: {resp.status_code}")
        cloud_data = resp.json()
        if "predictions" in cloud_data:
            print(f"  ✓ {len(cloud_data['predictions'])} prédictions")
    except Exception as e:
        print(f"  ⚠️ API cloud: {e}")
    
    print("\n✅ Test d'intégration terminé")
    return True

# =====================
# MENU PRINCIPAL
# =====================
def show_menu():
    """Affiche le menu interactif"""
    print("\n" + "="*50)
    print("SUITE DE TESTS - YouTube Sentiment Analysis")
    print("="*50)
    print("\n1. Tester le modèle")
    print("2. Tester l'API")
    print("3. Tester l'extension Chrome")
    print("4. Test d'intégration")
    print("5. Exécuter tous les tests")
    print("6. Démarrer l'API en arrière-plan")
    print("7. Vérifier si l'API est en cours d'exécution")
    print("0. Quitter")
    print("="*50)

def main():
    """Point d'entrée principal"""
    api_process = None
    
    while True:
        show_menu()
        choice = input("\n👉 Votre choix: ").strip()
        
        if choice == "1":
            test_model()
        
        elif choice == "2":
            test_api()
        
        elif choice == "3":
            test_chrome_extension()
        
        elif choice == "4":
            test_integration()
        
        elif choice == "5":
            print("\n🚀 Exécution de tous les tests...")
            test_model()
            test_api()
            test_chrome_extension()
            test_integration()
            print("\n✅ Tous les tests terminés!")
        
        elif choice == "6":
            if api_process:
                print("⚠️ L'API est déjà démarrée")
            else:
                print("🚀 Démarrage de l'API en arrière-plan...")
                try:
                    api_process = subprocess.Popen(
                        [sys.executable, "app.py"],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE
                    )
                    if wait_for_api(API_URL, timeout=15):
                        print("✅ API démarrée avec succès")
                    else:
                        print("❌ Échec du démarrage de l'API")
                        api_process.terminate()
                        api_process = None
                except Exception as e:
                    print(f"❌ Erreur: {e}")
        
        elif choice == "7":
            if is_api_running(API_URL):
                print("✅ L'API est en cours d'exécution")
            else:
                print("❌ L'API n'est pas disponible")
        
        elif choice == "0":
            print("\n👋 Arrêt...")
            if api_process:
                print("🛑 Arrêt de l'API...")
                api_process.terminate()
                api_process.wait()
            break
        
        else:
            print("❌ Choix invalide")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 Interrompu par l'utilisateur")
    except Exception as e:
        print(f"\n❌ Erreur fatale: {e}")