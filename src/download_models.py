"""
Script pour télécharger et cacher les modèles nécessaires
"""
import logging
from pathlib import Path
from transformers import CamembertTokenizer, CamembertForSequenceClassification
from sentence_transformers import SentenceTransformer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def download_models():
    """Télécharge tous les modèles nécessaires au projet"""
    
    models_to_download = [
        {# modele CamemBERT Base pour la classification
            'name': 'CamemBERT Base',
            'model_name': 'camembert/camembert-base',
            'type': 'transformers'
        },
        {# modele Sentence-CamemBERT pour les embeddings
            'name': 'Sentence-CamemBERT',
            'model_name': 'dangvantuan/sentence-camembert-large',
            'type': 'sentence-transformers'
        }
    ]
    
    logger.info("=== Téléchargement des Modèles ===")
    
    for model_info in models_to_download:
        logger.info(f"\nTéléchargement de {model_info['name']}...")
        
        try:
            if model_info['type'] == 'transformers':
                # Télécharger le tokenizer et le modèle
                tokenizer = CamembertTokenizer.from_pretrained(model_info['model_name'])
                model = CamembertForSequenceClassification.from_pretrained(
                    model_info['model_name'],
                    num_labels=4
                )
                logger.info(f"✅ {model_info['name']} téléchargé avec succès")
                
            elif model_info['type'] == 'sentence-transformers':
                # Télécharger le modèle Sentence-BERT
                model = SentenceTransformer(model_info['model_name'])
                logger.info(f"✅ {model_info['name']} téléchargé avec succès")
                
        except Exception as e:
            logger.error(f"❌ Erreur lors du téléchargement de {model_info['name']}: {e}")
            logger.info("Le modèle sera téléchargé lors de la première utilisation")
    
    logger.info("\n=== Téléchargement Terminé ===")
    logger.info("Les modèles sont maintenant en cache et prêts à être utilisés.")


if __name__ == "__main__":
    download_models()
