"""
Configuration centrale du projet d'analyse budgétaire
"""
import os
from pathlib import Path

# Chemins du projet
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# Créer les répertoires s'ils n'existent pas
for directory in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, OUTPUTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Configuration des modèles
CAMEMBERT_MODEL = "camembert/camembert-base"
SENTENCE_BERT_MODEL = "dangvantuan/sentence-camembert-large"

# Piliers de la SND30
SND30_PILLARS = [
    "Transformation structurelle de l'économie",
    "Développement du capital humain",
    "Promotion de l'emploi",
    "Gouvernance et décentralisation"
]

# Mots-clés par pilier (pour le bootstrapping initial)
PILLAR_KEYWORDS = {
    "Transformation structurelle de l'économie": [
        "industrie", "agriculture", "infrastructure", "énergie", "transport",
        "numérique", "technologie", "production", "investissement", "croissance",
        "modernisation", "développement économique", "pme", "entrepreneuriat"
    ],
    "Développement du capital humain": [
        "éducation", "santé", "formation", "école", "université", "hôpital",
        "médical", "enseignement", "jeunesse", "nutrition", "protection sociale",
        "genre", "femme", "enfant", "famille"
    ],
    "Promotion de l'emploi": [
        "emploi", "travail", "formation professionnelle", "insertion",
        "apprentissage", "stage", "qualification", "compétence", "recrutement",
        "chômage", "auto-emploi", "entrepreneuriat jeune"
    ],
    "Gouvernance et décentralisation": [
        "gouvernance", "décentralisation", "administration", "réforme",
        "institution", "justice", "sécurité", "état de droit", "transparence",
        "corruption", "collectivité", "commune", "région", "déconcentration"
    ]
}

# Paramètres du modèle
MAX_LENGTH = 512  # Longueur maximale des séquences pour BERT
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
NUM_EPOCHS = 3
RANDOM_SEED = 42

# Seuils de similarité
SIMILARITY_THRESHOLD_HIGH = 0.8  # Très similaire
SIMILARITY_THRESHOLD_MEDIUM = 0.6  # Moyennement similaire
SIMILARITY_THRESHOLD_LOW = 0.4  # Peu similaire

# Configuration du clustering
N_CLUSTERS_KMEANS = 10  # Nombre de clusters pour détecter les thèmes émergents

# Paramètres de visualisation
PLOTLY_TEMPLATE = "plotly_white"
COLOR_PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

# Configuration Streamlit
STREAMLIT_CONFIG = {
    "page_title": "Audit Budgétaire Cameroun - NLP",
    "page_icon": "📊",
    "layout": "wide",
    "initial_sidebar_state": "expanded"
}
