"""
Module d'analyse statistique pour vérifier la conformité discours/budget
"""
import logging
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import chi2_contingency, pearsonr, spearmanr
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BudgetConformityAnalyzer:
    """Analyseur de conformité entre discours budgétaire et allocations réelles"""
    
    def __init__(self):
        self.results = {}
    
    def align_discourse_budget(self, articles_df: pd.DataFrame,
                              budget_df: pd.DataFrame,
                              pillar_column: str = 'predicted_pillar') -> pd.DataFrame:
        """
        Aligne les articles de loi avec les données budgétaires
        
        Args:
            articles_df: DataFrame des articles classifiés
            budget_df: DataFrame du Budget d'Investissement Public
            pillar_column: Colonne contenant le pilier SND30
            
        Returns:
            DataFrame consolidé
        """
        logger.info("Alignement discours-budget...")
        
        # Compter le nombre d'articles par pilier (intensité du discours)
        discourse_counts = articles_df[pillar_column].value_counts().to_dict()
        
        # Sommer les montants budgétaires par pilier
        if pillar_column in budget_df.columns and 'montant' in budget_df.columns:
            budget_sums = budget_df.groupby(pillar_column)['montant'].sum().to_dict()
        else:
            logger.warning("Colonnes manquantes dans budget_df pour l'analyse")
            budget_sums = {}
        
        # Créer un DataFrame consolidé
        from config import SND30_PILLARS
        alignment_data = []
        
        for pillar in SND30_PILLARS:
            alignment_data.append({
                'pillar': pillar,
                'discourse_count': discourse_counts.get(pillar, 0),
                'budget_amount': budget_sums.get(pillar, 0),
                'discourse_percentage': 0,
                'budget_percentage': 0
            })
        
        alignment_df = pd.DataFrame(alignment_data)
        
        # Calculer les pourcentages
        total_discourse = alignment_df['discourse_count'].sum()
        total_budget = alignment_df['budget_amount'].sum()
        
        if total_discourse > 0:
            alignment_df['discourse_percentage'] = \
                (alignment_df['discourse_count'] / total_discourse) * 100
        
        if total_budget > 0:
            alignment_df['budget_percentage'] = \
                (alignment_df['budget_amount'] / total_budget) * 100
        
        # Calculer l'écart
        alignment_df['gap'] = \
            alignment_df['discourse_percentage'] - alignment_df['budget_percentage']
        
        return alignment_df
    
    def test_chi_square(self, alignment_df: pd.DataFrame) -> Dict:
        """
        Test du Chi² pour vérifier l'indépendance discours/budget
        
        Args:
            alignment_df: DataFrame d'alignement
            
        Returns:
            Résultats du test
        """
        logger.info("Test du Chi² d'indépendance...")
        
        # Créer la table de contingence
        observed = np.array([
            alignment_df['discourse_count'].values,
            alignment_df['budget_amount'].values / alignment_df['budget_amount'].sum() * 
            alignment_df['discourse_count'].sum()  # Normaliser pour comparaison
        ])
        
        # Test du Chi²
        chi2, p_value, dof, expected = chi2_contingency(observed)
        
        results = {
            'chi2_statistic': chi2,
            'p_value': p_value,
            'degrees_of_freedom': dof,
            'expected_frequencies': expected,
            'significant': p_value < 0.05
        }
        
        logger.info(f"Chi² = {chi2:.2f}, p-value = {p_value:.4f}")
        
        if results['significant']:
            logger.info("❌ Le discours et le budget sont significativement différents")
        else:
            logger.info("✅ Le discours et le budget sont alignés")
        
        return results
    
    def test_correlation(self, alignment_df: pd.DataFrame) -> Dict:
        """
        Teste la corrélation entre discours et budget
        
        Args:
            alignment_df: DataFrame d'alignement
            
        Returns:
            Résultats de corrélation
        """
        logger.info("Tests de corrélation...")
        
        discourse = alignment_df['discourse_percentage'].values
        budget = alignment_df['budget_percentage'].values
        
        # Corrélation de Pearson (linéaire)
        pearson_r, pearson_p = pearsonr(discourse, budget)
        
        # Corrélation de Spearman (rang)
        spearman_r, spearman_p = spearmanr(discourse, budget)
        
        results = {
            'pearson_r': pearson_r,
            'pearson_p': pearson_p,
            'spearman_r': spearman_r,
            'spearman_p': spearman_p,
            'pearson_significant': pearson_p < 0.05,
            'spearman_significant': spearman_p < 0.05
        }
        
        logger.info(f"Corrélation de Pearson: r={pearson_r:.3f}, p={pearson_p:.4f}")
        logger.info(f"Corrélation de Spearman: ρ={spearman_r:.3f}, p={spearman_p:.4f}")
        
        return results
    
    def detect_anomalies(self, alignment_df: pd.DataFrame, threshold: float = 15.0) -> pd.DataFrame:
        """
        Détecte les anomalies (écarts importants discours/budget)
        
        Args:
            alignment_df: DataFrame d'alignement
            threshold: Seuil d'écart en pourcentage
            
        Returns:
            DataFrame des anomalies
        """
        anomalies = alignment_df[abs(alignment_df['gap']) > threshold].copy()
        
        anomalies['anomaly_type'] = anomalies['gap'].apply(
            lambda x: 'Sur-représentation discours' if x > 0 else 'Sous-représentation discours'
        )
        
        if len(anomalies) > 0:
            logger.warning(f"⚠️  {len(anomalies)} anomalies détectées:")
            for _, row in anomalies.iterrows():
                logger.warning(f"  - {row['pillar']}: écart de {row['gap']:.1f}%")
        else:
            logger.info("✅ Aucune anomalie détectée")
        
        return anomalies
    
    def calculate_alignment_score(self, alignment_df: pd.DataFrame) -> float:
        """
        Calcule un score d'alignement global (0-100)
        
        Args:
            alignment_df: DataFrame d'alignement
            
        Returns:
            Score d'alignement
        """
        # Utiliser l'erreur quadratique moyenne normalisée
        mse = np.mean(alignment_df['gap'] ** 2)
        
        # Convertir en score 0-100 (100 = parfaitement aligné)
        # Maximum théorique de MSE = 10000 (écart de 100% partout)
        score = max(0, 100 - np.sqrt(mse))
        
        logger.info(f"Score d'alignement: {score:.1f}/100")
        
        return score
    
    def temporal_analysis(self, articles_df: pd.DataFrame,
                         budget_df: pd.DataFrame,
                         pillar_column: str = 'predicted_pillar') -> pd.DataFrame:
        """
        Analyse temporelle de l'alignement
        
        Args:
            articles_df: DataFrame des articles avec colonne 'year'
            budget_df: DataFrame du budget avec colonne 'year'
            pillar_column: Colonne du pilier
            
        Returns:
            DataFrame avec évolution temporelle
        """
        years = sorted(set(articles_df['year'].unique()) & set(budget_df['year'].unique()))
        
        temporal_data = []
        
        for year in years:
            year_articles = articles_df[articles_df['year'] == year]
            year_budget = budget_df[budget_df['year'] == year]
            
            alignment = self.align_discourse_budget(
                year_articles, year_budget, pillar_column
            )
            
            score = self.calculate_alignment_score(alignment)
            
            temporal_data.append({
                'year': year,
                'alignment_score': score,
                'mean_gap': alignment['gap'].abs().mean()
            })
        
        return pd.DataFrame(temporal_data)
    
    def visualize_alignment(self, alignment_df: pd.DataFrame) -> go.Figure:
        """
        Visualise l'alignement discours/budget
        
        Args:
            alignment_df: DataFrame d'alignement
            
        Returns:
            Figure Plotly
        """
        fig = go.Figure()
        
        pillars = alignment_df['pillar'].tolist()
        
        # Barres pour le discours
        fig.add_trace(go.Bar(
            name='Discours (% articles)',
            x=pillars,
            y=alignment_df['discourse_percentage'],
            marker_color='lightblue',
            text=alignment_df['discourse_percentage'].round(1),
            textposition='outside'
        ))
        
        # Barres pour le budget
        fig.add_trace(go.Bar(
            name='Budget (% allocations)',
            x=pillars,
            y=alignment_df['budget_percentage'],
            marker_color='darkblue',
            text=alignment_df['budget_percentage'].round(1),
            textposition='outside'
        ))
        
        fig.update_layout(
            title="Alignement Discours vs Budget par Pilier SND30",
            xaxis_title="Piliers SND30",
            yaxis_title="Pourcentage (%)",
            barmode='group',
            width=1000,
            height=600,
            legend=dict(x=0.7, y=0.95)
        )
        
        return fig
    
    def visualize_gap_heatmap(self, alignment_df: pd.DataFrame) -> go.Figure:
        """
        Carte de chaleur des écarts
        
        Args:
            alignment_df: DataFrame d'alignement
            
        Returns:
            Figure Plotly
        """
        # Créer une matrice pour la heatmap
        data = alignment_df[['discourse_percentage', 'budget_percentage', 'gap']].T
        data.columns = alignment_df['pillar']
        
        fig = go.Figure(data=go.Heatmap(
            z=data.values,
            x=data.columns,
            y=['Discours %', 'Budget %', 'Écart'],
            colorscale='RdYlGn_r',
            zmid=0,
            text=np.round(data.values, 1),
            texttemplate='%{text}',
            textfont={"size": 10},
            colorbar=dict(title="Valeur")
        ))
        
        fig.update_layout(
            title="Carte de Chaleur: Discours, Budget et Écarts",
            width=1000,
            height=400
        )
        
        return fig
    
    def generate_report(self, alignment_df: pd.DataFrame,
                       chi2_results: Dict, corr_results: Dict,
                       anomalies: pd.DataFrame) -> str:
        """
        Génère un rapport textuel de l'analyse
        
        Args:
            alignment_df: DataFrame d'alignement
            chi2_results: Résultats du test Chi²
            corr_results: Résultats de corrélation
            anomalies: DataFrame des anomalies
            
        Returns:
            Rapport textuel
        """
        score = self.calculate_alignment_score(alignment_df)
        
        report = f"""
=== RAPPORT D'ANALYSE DE CONFORMITÉ BUDGÉTAIRE ===

1. SCORE D'ALIGNEMENT GLOBAL
   Score: {score:.1f}/100
   Interprétation: {'✅ Bon alignement' if score > 70 else '⚠️ Alignement moyen' if score > 50 else '❌ Faible alignement'}

2. TEST DU CHI² (Indépendance)
   Statistique χ²: {chi2_results['chi2_statistic']:.2f}
   p-value: {chi2_results['p_value']:.4f}
   Conclusion: {'Les distributions sont significativement différentes' if chi2_results['significant'] else 'Les distributions sont similaires'}

3. CORRÉLATIONS
   Pearson (linéaire): r={corr_results['pearson_r']:.3f}, p={corr_results['pearson_p']:.4f}
   Spearman (rang): ρ={corr_results['spearman_r']:.3f}, p={corr_results['spearman_p']:.4f}
   
4. ANOMALIES DÉTECTÉES
   Nombre d'anomalies: {len(anomalies)}
"""
        
        if len(anomalies) > 0:
            report += "\n   Détail des anomalies:\n"
            for _, row in anomalies.iterrows():
                report += f"   - {row['pillar']}: écart de {row['gap']:.1f}% ({row['anomaly_type']})\n"
        
        report += f"""
5. RÉPARTITION PAR PILIER
"""
        for _, row in alignment_df.iterrows():
            report += f"""
   {row['pillar']}:
   - Discours: {row['discourse_percentage']:.1f}%
   - Budget: {row['budget_percentage']:.1f}%
   - Écart: {row['gap']:.1f}%
"""
        
        return report


def main():
    """Fonction principale d'analyse de conformité"""
    from config import PROCESSED_DATA_DIR, OUTPUTS_DIR
    
    # Charger les données (simulées pour l'exemple)
    logger.info("Chargement des données...")
    
    # Cette fonction nécessite des données réelles
    # Pour l'instant, créons des données exemple
    from config import SND30_PILLARS
    
    alignment_data = {
        'pillar': SND30_PILLARS,
        'discourse_count': [45, 30, 20, 25],
        'budget_amount': [3500, 2800, 1500, 2200],
        'discourse_percentage': [37.5, 25.0, 16.7, 20.8],
        'budget_percentage': [35.0, 28.0, 15.0, 22.0],
        'gap': [2.5, -3.0, 1.7, -1.2]
    }
    
    alignment_df = pd.DataFrame(alignment_data)
    
    # Initialiser l'analyseur
    analyzer = BudgetConformityAnalyzer()
    
    # Tests statistiques
    chi2_results = analyzer.test_chi_square(alignment_df)
    corr_results = analyzer.test_correlation(alignment_df)
    anomalies = analyzer.detect_anomalies(alignment_df, threshold=10.0)
    
    # Générer le rapport
    report = analyzer.generate_report(alignment_df, chi2_results, corr_results, anomalies)
    print(report)
    
    # Sauvegarder le rapport
    with open(OUTPUTS_DIR / "conformity_report.txt", 'w', encoding='utf-8') as f:
        f.write(report)
    
    # Visualisations
    fig1 = analyzer.visualize_alignment(alignment_df)
    fig1.write_html(OUTPUTS_DIR / "alignment_chart.html")
    
    fig2 = analyzer.visualize_gap_heatmap(alignment_df)
    fig2.write_html(OUTPUTS_DIR / "gap_heatmap.html")
    
    logger.info(f"Résultats sauvegardés dans {OUTPUTS_DIR}")


if __name__ == "__main__":
    main()
