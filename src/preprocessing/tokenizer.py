"""
Module de tokenisation et de prétraitement pour CamemBERT
"""
import re
import logging
from typing import List, Dict
import pandas as pd
from transformers import CamembertTokenizer
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TextPreprocessor:
    """Préprocesseur de texte pour les modèles Transformers"""
    
    def __init__(self, model_name: str = "camembert/camembert-base"):
        """
        Initialise le preprocesseur avec le tokenizer CamemBERT
        
        Args:
            model_name: Nom du modèle HuggingFace
        """
        logger.info(f"Chargement du tokenizer {model_name}")
        self.tokenizer = CamembertTokenizer.from_pretrained(model_name)
        self.model_name = model_name
    
    def normalize_text(self, text: str) -> str:
        """
        Normalise le texte (minuscules, ponctuation standardisée)
        
        Args:
            text: Texte brut
            
        Returns:
            Texte normalisé
        """
        # Minuscules
        text = text.lower()
        
        # Normaliser les espaces
        text = re.sub(r'\s+', ' ', text)
        
        # Normaliser la ponctuation
        text = text.replace("'", "'")
        text = text.replace("'", "'")
        text = text.replace('"', '"')
        text = text.replace('"', '"')
        
        # Supprimer les caractères spéciaux problématiques
        text = re.sub(r'[^\w\s.,;!?:()\-€\']', ' ', text)
        
        return text.strip()
    
    def tokenize_text(self, text: str, max_length: int = 512) -> Dict:
        """
        Tokenise un texte avec CamemBERT
        
        Args:
            text: Texte à tokeniser
            max_length: Longueur maximale de la séquence
            
        Returns:
            Dictionnaire avec input_ids, attention_mask, etc.
        """
        encoding = self.tokenizer(
            text,
            max_length=max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        return encoding
    
    def tokenize_batch(self, texts: List[str], max_length: int = 512) -> Dict:
        """
        Tokenise un batch de textes
        
        Args:
            texts: Liste de textes
            max_length: Longueur maximale
            
        Returns:
            Dictionnaire avec les encodages
        """
        encodings = self.tokenizer(
            texts,
            max_length=max_length,
            padding=True,
            truncation=True,
            return_tensors='pt'
        )
        return encodings
    
    def extract_keywords(self, text: str, top_n: int = 10) -> List[str]:
        """
        Extrait les mots-clés importants d'un texte
        (version simple basée sur la fréquence)
        
        Args:
            text: Texte source
            top_n: Nombre de mots-clés à retourner
            
        Returns:
            Liste de mots-clés
        """
        # Normaliser
        normalized = self.normalize_text(text)
        
        # Tokeniser en mots
        words = re.findall(r'\b\w+\b', normalized)
        
        # Filtrer les stop words (version simplifiée)
        stopwords = {'le', 'la', 'les', 'de', 'du', 'des', 'un', 'une', 'et', 
                     'ou', 'mais', 'pour', 'dans', 'sur', 'avec', 'par', 'ce',
                     'cette', 'ces', 'à', 'au', 'aux', 'est', 'sont', 'être',
                     'avoir', 'qui', 'que', 'dont', 'où', 'il', 'elle', 'ils',
                     'elles', 'son', 'sa', 'ses'}
        
        # Compter les mots (en excluant les stopwords et mots courts)
        word_freq = {}
        for word in words:
            if word not in stopwords and len(word) > 3:
                word_freq[word] = word_freq.get(word, 0) + 1
        
        # Trier par fréquence
        sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
        
        return [word for word, _ in sorted_words[:top_n]]
    
    def split_into_sentences(self, text: str) -> List[str]:
        """
        Découpe un texte en phrases
        
        Args:
            text: Texte source
            
        Returns:
            Liste de phrases
        """
        # Pattern pour détecter les fins de phrases
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]
    
    def create_sliding_windows(self, text: str, window_size: int = 256, 
                               stride: int = 128) -> List[str]:
        """
        Crée des fenêtres glissantes pour traiter de longs textes
        
        Args:
            text: Texte source
            window_size: Taille de la fenêtre en tokens
            stride: Décalage entre fenêtres
            
        Returns:
            Liste de segments de texte
        """
        # Tokeniser le texte complet
        tokens = self.tokenizer.tokenize(text)
        
        windows = []
        for i in range(0, len(tokens), stride):
            window_tokens = tokens[i:i + window_size]
            if len(window_tokens) < 50:  # Ignorer les fenêtres trop petites
                break
            window_text = self.tokenizer.convert_tokens_to_string(window_tokens)
            windows.append(window_text)
        
        return windows
    
    def preprocess_dataframe(self, df: pd.DataFrame, text_column: str,
                            max_length: int = 512) -> pd.DataFrame:
        """
        Prétraite un DataFrame contenant du texte
        
        Args:
            df: DataFrame source
            text_column: Nom de la colonne contenant le texte
            max_length: Longueur max pour la tokenisation
            
        Returns:
            DataFrame avec colonnes supplémentaires (normalized, keywords, etc.)
        """
        logger.info(f"Prétraitement de {len(df)} textes...")
        
        df = df.copy()
        
        # Normaliser les textes
        tqdm.pandas(desc="Normalisation")
        df['normalized_text'] = df[text_column].progress_apply(self.normalize_text)
        
        # Extraire les mots-clés
        tqdm.pandas(desc="Extraction keywords")
        df['keywords'] = df['normalized_text'].progress_apply(
            lambda x: ', '.join(self.extract_keywords(x, top_n=5))
        )
        
        # Compter les tokens
        tqdm.pandas(desc="Comptage tokens")
        df['num_tokens'] = df['normalized_text'].progress_apply(
            lambda x: len(self.tokenizer.tokenize(x))
        )
        
        # Marquer les textes qui nécessitent un découpage
        df['needs_splitting'] = df['num_tokens'] > max_length
        
        logger.info(f"Prétraitement terminé. {df['needs_splitting'].sum()} textes "
                   f"nécessitent un découpage.")
        
        return df


def main():
    """Fonction de test du preprocesseur"""
    from config import PROCESSED_DATA_DIR, CAMEMBERT_MODEL
    
    # Charger les articles extraits
    articles_path = PROCESSED_DATA_DIR / "articles_lf.csv"
    
    if not articles_path.exists():
        logger.error(f"Fichier {articles_path} non trouvé. "
                    f"Exécutez d'abord extract_pdf.py")
        return
    
    df = pd.read_csv(articles_path)
    logger.info(f"Chargé {len(df)} articles")
    
    # Initialiser le preprocesseur
    preprocessor = TextPreprocessor(CAMEMBERT_MODEL)
    
    # Prétraiter
    df_processed = preprocessor.preprocess_dataframe(df, 'content')
    
    # Sauvegarder
    output_path = PROCESSED_DATA_DIR / "articles_preprocessed.csv"
    df_processed.to_csv(output_path, index=False, encoding='utf-8')
    logger.info(f"Résultats sauvegardés dans {output_path}")
    
    # Afficher quelques statistiques
    print("\n=== Statistiques ===")
    print(f"Nombre moyen de tokens: {df_processed['num_tokens'].mean():.0f}")
    print(f"Nombre max de tokens: {df_processed['num_tokens'].max()}")
    print(f"Articles à découper: {df_processed['needs_splitting'].sum()}")


if __name__ == "__main__":
    main()
