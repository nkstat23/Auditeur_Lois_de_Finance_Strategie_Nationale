"""
Module d'audit sémantique utilisant Sentence-BERT pour comparer les lois de finances
"""
import logging
from typing import List, Dict, Tuple
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import plotly.graph_objects as go
import plotly.express as px
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SemanticAuditor:
    """Auditeur sémantique pour comparer les Lois de Finances"""
    
    def __init__(self, model_name: str = "dangvantuan/sentence-camembert-large"):
        """
        Initialise l'auditeur avec Sentence-BERT
        
        Args:
            model_name: Modèle Sentence-Transformers pour le français
        """
        logger.info(f"Chargement du modèle {model_name}")
        self.model = SentenceTransformer(model_name)
        self.embeddings_cache = {}
    
    def encode_texts(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Encode une liste de textes en embeddings
        
        Args:
            texts: Liste de textes
            batch_size: Taille du batch
            
        Returns:
            Matrice d'embeddings (n_texts, embedding_dim)
        """
        logger.info(f"Encodage de {len(texts)} textes...")
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True
        )
        return embeddings
    
    def compute_similarity_matrix(self, embeddings1: np.ndarray, 
                                  embeddings2: np.ndarray = None) -> np.ndarray:
        """
        Calcule la matrice de similarité cosinus
        
        Args:
            embeddings1: Première matrice d'embeddings
            embeddings2: Deuxième matrice (si None, calcule embeddings1 vs embeddings1)
            
        Returns:
            Matrice de similarité
        """
        if embeddings2 is None:
            embeddings2 = embeddings1
        
        similarity = cosine_similarity(embeddings1, embeddings2)
        return similarity
    
    def compare_years(self, df: pd.DataFrame, year1: int, year2: int,
                     text_column: str = 'content') -> Dict:
        """
        Compare les articles de deux années différentes
        
        Args:
            df: DataFrame contenant les articles
            year1: Première année
            year2: Deuxième année
            text_column: Colonne contenant le texte
            
        Returns:
            Dictionnaire avec les résultats de comparaison
        """
        logger.info(f"=== Comparaison LF {year1} vs LF {year2} ===")
        
        # Filtrer par année
        df1 = df[df['year'] == year1].copy()
        df2 = df[df['year'] == year2].copy()
        
        logger.info(f"LF {year1}: {len(df1)} articles")
        logger.info(f"LF {year2}: {len(df2)} articles")
        
        # Encoder les textes
        embeddings1 = self.encode_texts(df1[text_column].tolist())
        embeddings2 = self.encode_texts(df2[text_column].tolist())
        
        # Calculer la similarité croisée
        similarity_matrix = self.compute_similarity_matrix(embeddings1, embeddings2)
        
        # Trouver les articles les plus similaires
        max_similarities = similarity_matrix.max(axis=1)
        best_matches = similarity_matrix.argmax(axis=1)
        
        # Statistiques globales
        results = {
            'year1': year1,
            'year2': year2,
            'similarity_matrix': similarity_matrix,
            'mean_similarity': similarity_matrix.mean(),
            'median_similarity': np.median(similarity_matrix),
            'std_similarity': similarity_matrix.std(),
            'embeddings1': embeddings1,
            'embeddings2': embeddings2,
            'df1': df1,
            'df2': df2
        }
        
        # Ajouter les scores de similarité au DataFrame
        df1['best_match_year2'] = [df2.iloc[idx]['article_id'] 
                                     for idx in best_matches]
        df1['similarity_score'] = max_similarities
        
        results['df1_with_matches'] = df1
        
        # Détecter les changements significatifs
        threshold_low = 0.5
        changed_articles = df1[df1['similarity_score'] < threshold_low]
        results['changed_articles'] = changed_articles
        
        logger.info(f"Similarité moyenne: {results['mean_similarity']:.3f}")
        logger.info(f"Articles avec changements significatifs: {len(changed_articles)}")
        
        return results
    
    def detect_semantic_drift(self, df: pd.DataFrame, 
                             text_column: str = 'content',
                             by_pillar: bool = False) -> pd.DataFrame:
        """
        Détecte le glissement sémantique dans le temps
        
        Args:
            df: DataFrame avec articles de plusieurs années
            text_column: Colonne de texte
            by_pillar: Si True, analyse par pilier SND30
            
        Returns:
            DataFrame avec métriques de drift
        """
        years = sorted(df['year'].unique())
        logger.info(f"Analyse du drift sur {len(years)} années: {years}")
        
        drift_data = []
        
        for i in range(len(years) - 1):
            year1, year2 = years[i], years[i + 1]
            
            if by_pillar and 'snd30_pillar' in df.columns:
                # Analyse par pilier
                for pillar in df['snd30_pillar'].unique():
                    df_pillar = df[df['snd30_pillar'] == pillar]
                    if len(df_pillar) > 0:
                        comparison = self.compare_years(
                            df_pillar, year1, year2, text_column
                        )
                        drift_data.append({
                            'year1': year1,
                            'year2': year2,
                            'pillar': pillar,
                            'mean_similarity': comparison['mean_similarity'],
                            'drift_score': 1 - comparison['mean_similarity']
                        })
            else:
                # Analyse globale
                comparison = self.compare_years(df, year1, year2, text_column)
                drift_data.append({
                    'year1': year1,
                    'year2': year2,
                    'mean_similarity': comparison['mean_similarity'],
                    'drift_score': 1 - comparison['mean_similarity']
                })
        
        return pd.DataFrame(drift_data)
    
    def visualize_similarity_heatmap(self, similarity_matrix: np.ndarray,
                                    labels1: List[str], labels2: List[str],
                                    title: str = "Matrice de Similarité") -> go.Figure:
        """
        Crée une heatmap de la matrice de similarité
        
        Args:
            similarity_matrix: Matrice de similarité
            labels1: Labels pour les lignes
            labels2: Labels pour les colonnes
            title: Titre du graphique
            
        Returns:
            Figure Plotly
        """
        fig = go.Figure(data=go.Heatmap(
            z=similarity_matrix,
            x=labels2,
            y=labels1,
            colorscale='RdYlGn',
            zmid=0.5,
            text=np.round(similarity_matrix, 2),
            texttemplate='%{text}',
            textfont={"size": 8},
            colorbar=dict(title="Similarité")
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title="Articles LF Année 2",
            yaxis_title="Articles LF Année 1",
            width=1000,
            height=800
        )
        
        return fig
    
    def visualize_drift_over_time(self, drift_df: pd.DataFrame) -> go.Figure:
        """
        Visualise le glissement sémantique dans le temps
        
        Args:
            drift_df: DataFrame avec les scores de drift
            
        Returns:
            Figure Plotly
        """
        fig = go.Figure()
        
        if 'pillar' in drift_df.columns:
            # Graphique par pilier
            for pillar in drift_df['pillar'].unique():
                pillar_data = drift_df[drift_df['pillar'] == pillar]
                fig.add_trace(go.Scatter(
                    x=[f"{row['year1']}-{row['year2']}" 
                       for _, row in pillar_data.iterrows()],
                    y=pillar_data['drift_score'],
                    mode='lines+markers',
                    name=pillar,
                    line=dict(width=2)
                ))
        else:
            # Graphique global
            fig.add_trace(go.Scatter(
                x=[f"{row['year1']}-{row['year2']}" 
                   for _, row in drift_df.iterrows()],
                y=drift_df['drift_score'],
                mode='lines+markers',
                name='Drift Global',
                line=dict(width=3, color='blue'),
                marker=dict(size=10)
            ))
        
        fig.update_layout(
            title="Évolution du Glissement Sémantique",
            xaxis_title="Période",
            yaxis_title="Score de Drift (0=identique, 1=très différent)",
            hovermode='x unified',
            width=1000,
            height=500
        )
        
        # Ajouter une ligne de seuil
        fig.add_hline(y=0.3, line_dash="dash", line_color="red",
                     annotation_text="Seuil d'alerte")
        
        return fig
    
    def find_emerging_themes(self, embeddings: np.ndarray, texts: List[str],
                            n_clusters: int = 10) -> Dict:
        """
        Identifie les thèmes émergents via clustering
        
        Args:
            embeddings: Matrice d'embeddings
            texts: Textes correspondants
            n_clusters: Nombre de clusters
            
        Returns:
            Dictionnaire avec les clusters et thèmes
        """
        from sklearn.cluster import KMeans
        
        logger.info(f"Clustering en {n_clusters} thèmes...")
        
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(embeddings)
        
        # Analyser chaque cluster
        themes = {}
        for i in range(n_clusters):
            cluster_texts = [texts[j] for j in range(len(texts)) 
                           if cluster_labels[j] == i]
            
            # Extraire les mots clés du cluster (version simple)
            all_words = ' '.join(cluster_texts).lower().split()
            from collections import Counter
            word_freq = Counter(all_words)
            top_words = [w for w, _ in word_freq.most_common(10) 
                        if len(w) > 4]
            
            themes[f"Thème {i+1}"] = {
                'size': len(cluster_texts),
                'keywords': top_words[:5],
                'sample_texts': cluster_texts[:3]
            }
        
        return themes


def main():
    """Fonction de test de l'auditeur sémantique"""
    from config import PROCESSED_DATA_DIR, OUTPUTS_DIR
    
    # Charger les données
    articles_path = PROCESSED_DATA_DIR / "articles_preprocessed.csv"
    if not articles_path.exists():
        logger.error(f"Fichier {articles_path} introuvable")
        return
    
    df = pd.read_csv(articles_path)
    
    # Initialiser l'auditeur
    auditor = SemanticAuditor()
    
    # Comparer deux années (si disponibles)
    years = sorted(df['year'].unique())
    if len(years) >= 2:
        year1, year2 = years[0], years[1]
        results = auditor.compare_years(df, year1, year2, 'normalized_text')
        
        # Sauvegarder les résultats
        results['df1_with_matches'].to_csv(
            OUTPUTS_DIR / f"comparison_{year1}_vs_{year2}.csv",
            index=False
        )
        
        # Créer la heatmap
        fig = auditor.visualize_similarity_heatmap(
            results['similarity_matrix'][:20, :20],  # Limiter pour lisibilité
            results['df1']['article_id'].tolist()[:20],
            results['df2']['article_id'].tolist()[:20],
            f"Similarité LF {year1} vs {year2}"
        )
        fig.write_html(OUTPUTS_DIR / "similarity_heatmap.html")
        
        # Détecter le drift
        drift_df = auditor.detect_semantic_drift(df, 'normalized_text')
        drift_fig = auditor.visualize_drift_over_time(drift_df)
        drift_fig.write_html(OUTPUTS_DIR / "semantic_drift.html")
        
        logger.info(f"Visualisations sauvegardées dans {OUTPUTS_DIR}")


if __name__ == "__main__":
    main()
