"""
Dashboard Streamlit pour l'Audit Budgétaire du Cameroun
Baromètre de Glissement Sémantique et Analyse de Conformité
"""
import streamlit as st
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Ajouter le répertoire src au path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from config import SND30_PILLARS, OUTPUTS_DIR, PROCESSED_DATA_DIR
from embeddings.semantic_audit import SemanticAuditor
from classification.classify_snd30 import SND30Classifier
from analysis.conformity import BudgetConformityAnalyzer

# Configuration de la page
st.set_page_config(
    page_title="Audit Budgétaire Cameroun - NLP",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Style CSS personnalisé
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .pillar-tag {
        display: inline-block;
        padding: 0.25rem 0.5rem;
        margin: 0.25rem;
        border-radius: 0.25rem;
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    """Charge les données depuis les fichiers CSV"""
    try:
        articles_path = PROCESSED_DATA_DIR / "articles_preprocessed.csv"
        if articles_path.exists():
            return pd.read_csv(articles_path)
        else:
            return None
    except Exception as e:
        st.error(f"Erreur lors du chargement des données: {e}")
        return None


@st.cache_resource
def load_models():
    """Charge les modèles NLP"""
    try:
        auditor = SemanticAuditor()
        # Le classificateur nécessiterait un modèle entraîné
        # classifier = SND30Classifier()
        return auditor, None
    except Exception as e:
        st.warning(f"Les modèles ne sont pas encore chargés: {e}")
        return None, None


def main():
    """Fonction principale du dashboard"""
    
    # Header
    st.markdown('<h1 class="main-header">🇨🇲 Audit Budgétaire Cameroun par IA</h1>', 
                unsafe_allow_html=True)
    st.markdown("### Analyse des Lois de Finances via Deep Learning (CamemBERT)")
    
    # Sidebar
    st.sidebar.title("⚙️ Configuration")
    st.sidebar.markdown("---")
    
    # Sélection de la page
    page = st.sidebar.radio(
        "Navigation",
        ["🏠 Accueil", "📈 Baromètre Sémantique", "🎯 Classification SND30", 
         "📊 Analyse de Conformité", "📚 À propos"]
    )
    
    st.sidebar.markdown("---")
    st.sidebar.info("""
    **Projet ISSEA Yaoundé**
    
    Utilise les Transformers (CamemBERT) pour analyser automatiquement 
    les finances publiques du Cameroun.
    """)
    
    # Pages
    if page == "🏠 Accueil":
        page_accueil()
    elif page == "📈 Baromètre Sémantique":
        page_barometre_semantique()
    elif page == "🎯 Classification SND30":
        page_classification()
    elif page == "📊 Analyse de Conformité":
        page_conformite()
    elif page == "📚 À propos":
        page_about()


def page_accueil():
    """Page d'accueil du dashboard"""
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🎯 Objectifs du Projet")
        st.markdown("""
        1. **Audit Sémantique**: Comparer les Lois de Finances 2024 vs 2025
        2. **Classification Automatique**: Ranger les dépenses dans les piliers SND30
        3. **Analyse de Conformité**: Vérifier l'alignement discours/budget
        """)
        
        st.subheader("📊 Piliers SND30")
        for i, pillar in enumerate(SND30_PILLARS, 1):
            color = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"][i-1]
            st.markdown(f'<span class="pillar-tag" style="background-color:{color}20; color:{color}; border: 1px solid {color}">{i}. {pillar}</span>', 
                       unsafe_allow_html=True)
    
    with col2:
        st.subheader("🛠️ Stack Technique")
        st.markdown("""
        - **Modèle NLP**: CamemBERT (BERT pour le français)
        - **Embeddings**: Sentence-BERT
        - **Framework**: PyTorch + Hugging Face Transformers
        - **Visualisation**: Streamlit + Plotly
        """)
        
        st.subheader("📈 Métriques Clés")
        
        # Métriques simulées (à remplacer par de vraies données)
        col_m1, col_m2, col_m3 = st.columns(3)
        with col_m1:
            st.metric("F1-Score", "0.87", "+0.05")
        with col_m2:
            st.metric("Similarité", "0.72", "-0.08")
        with col_m3:
            st.metric("Alignement", "78/100", "+3")
    
    st.markdown("---")
    
    # Statut des données
    st.subheader("📁 Statut des Données")
    
    df = load_data()
    if df is not None:
        st.success(f"✅ Données chargées: {len(df)} articles")
        
        # Statistiques
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Années disponibles", len(df['year'].unique()))
        with col2:
            st.metric("Articles totaux", len(df))
        with col3:
            if 'snd30_pillar' in df.columns:
                st.metric("Articles classifiés", df['snd30_pillar'].notna().sum())
    else:
        st.warning("⚠️ Aucune donnée chargée. Veuillez exécuter le pipeline de prétraitement.")
        
        with st.expander("📖 Instructions de démarrage"):
            st.code("""
# 1. Placer les PDFs dans data/raw/
# 2. Exécuter l'extraction
python src/preprocessing/extract_pdf.py

# 3. Prétraiter les textes
python src/preprocessing/tokenizer.py

# 4. Lancer le dashboard
streamlit run dashboard/app.py
            """, language="bash")


def page_barometre_semantique():
    """Page du baromètre de glissement sémantique"""
    
    st.header("📈 Baromètre de Glissement Sémantique")
    st.markdown("Mesure l'évolution des priorités budgétaires entre les années")
    
    df = load_data()
    
    if df is None or 'year' not in df.columns:
        st.error("Données non disponibles pour cette analyse")
        return
    
    # Sélection des années
    years = sorted(df['year'].unique())
    
    col1, col2 = st.columns(2)
    with col1:
        year1 = st.selectbox("Année 1", years, index=0)
    with col2:
        year2 = st.selectbox("Année 2", years, index=min(1, len(years)-1))
    
    if year1 == year2:
        st.warning("Veuillez sélectionner deux années différentes")
        return
    
    if st.button("🔍 Lancer l'Analyse Sémantique"):
        with st.spinner("Calcul des embeddings et similarités..."):
            auditor, _ = load_models()
            
            if auditor is None:
                st.error("Le modèle Sentence-BERT n'est pas chargé")
                return
            
            # Comparaison
            results = auditor.compare_years(df, year1, year2, 'normalized_text')
            
            # Afficher les résultats
            st.success("✅ Analyse terminée")
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Similarité Moyenne", f"{results['mean_similarity']:.2%}")
            with col2:
                st.metric("Écart-type", f"{results['std_similarity']:.3f}")
            with col3:
                drift_score = 1 - results['mean_similarity']
                st.metric("Score de Drift", f"{drift_score:.2%}", 
                         delta=f"{'⚠️ Élevé' if drift_score > 0.3 else '✅ Faible'}")
            
            # Visualisation
            st.subheader("Matrice de Similarité")
            fig = auditor.visualize_similarity_heatmap(
                results['similarity_matrix'][:20, :20],
                results['df1']['article_id'].tolist()[:20],
                results['df2']['article_id'].tolist()[:20],
                f"Similarité LF {year1} vs {year2}"
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Articles avec changements
            st.subheader("Articles avec Changements Significatifs")
            changed = results['changed_articles']
            if len(changed) > 0:
                st.dataframe(
                    changed[['article_id', 'similarity_score', 'best_match_year2']].head(10),
                    use_container_width=True
                )
            else:
                st.info("Aucun changement significatif détecté")


def page_classification():
    """Page de classification SND30"""
    
    st.header("🎯 Classification Automatique SND30")
    st.markdown("Classification des articles/dépenses dans les 4 piliers de la SND30")
    
    df = load_data()
    
    if df is None:
        st.error("Données non disponibles")
        return
    
    # Afficher la distribution si déjà classifié
    if 'snd30_pillar' in df.columns or 'predicted_pillar' in df.columns:
        pillar_col = 'predicted_pillar' if 'predicted_pillar' in df.columns else 'snd30_pillar'
        
        st.subheader("Distribution par Pilier")
        
        distribution = df[pillar_col].value_counts()
        
        # Graphique en barres
        import plotly.express as px
        fig = px.bar(
            x=distribution.index,
            y=distribution.values,
            labels={'x': 'Pilier SND30', 'y': 'Nombre d\'articles'},
            title="Répartition des Articles par Pilier",
            color=distribution.values,
            color_continuous_scale='Blues'
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Tableau de données
        st.subheader("Exemples d'Articles Classifiés")
        sample = df[[pillar_col, 'article_id', 'normalized_text']].head(20)
        st.dataframe(sample, use_container_width=True)
        
        # Métriques de confiance (si disponibles)
        if 'confidence' in df.columns:
            st.subheader("Métriques de Confiance")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Confiance Moyenne", f"{df['confidence'].mean():.2%}")
            with col2:
                st.metric("Confiance Min", f"{df['confidence'].min():.2%}")
            with col3:
                high_conf = (df['confidence'] > 0.8).sum()
                st.metric("Haute Confiance (>80%)", f"{high_conf}/{len(df)}")
    else:
        st.warning("Les articles n'ont pas encore été classifiés")
        st.info("Exécutez `python src/classification/classify_snd30.py` pour classifier les articles")


def page_conformite():
    """Page d'analyse de conformité"""
    
    st.header("📊 Analyse de Conformité Discours-Budget")
    st.markdown("Vérifie l'alignement entre le discours budgétaire et les allocations réelles")
    
    # Données simulées pour la démonstration
    from config import SND30_PILLARS
    
    alignment_data = {
        'pillar': SND30_PILLARS,
        'discourse_percentage': [37.5, 25.0, 16.7, 20.8],
        'budget_percentage': [35.0, 28.0, 15.0, 22.0],
        'gap': [2.5, -3.0, 1.7, -1.2]
    }
    
    alignment_df = pd.DataFrame(alignment_data)
    
    # Score global
    analyzer = BudgetConformityAnalyzer()
    score = analyzer.calculate_alignment_score(alignment_df)
    
    st.subheader("🎯 Score d'Alignement Global")
    
    # Jauge de score
    import plotly.graph_objects as go
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=score,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "Alignement Discours-Budget"},
        delta={'reference': 70},
        gauge={
            'axis': {'range': [None, 100]},
            'bar': {'color': "darkblue"},
            'steps': [
                {'range': [0, 50], 'color': "lightcoral"},
                {'range': [50, 70], 'color': "lightyellow"},
                {'range': [70, 100], 'color': "lightgreen"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 70
            }
        }
    ))
    
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)
    
    # Graphique de comparaison
    st.subheader("Comparaison par Pilier")
    fig_align = analyzer.visualize_alignment(alignment_df)
    st.plotly_chart(fig_align, use_container_width=True)
    
    # Carte de chaleur des écarts
    st.subheader("Carte des Écarts")
    fig_heat = analyzer.visualize_gap_heatmap(alignment_df)
    st.plotly_chart(fig_heat, use_container_width=True)
    
    # Tableau détaillé
    st.subheader("Détails par Pilier")
    st.dataframe(alignment_df.style.background_gradient(
        subset=['gap'], cmap='RdYlGn_r', vmin=-10, vmax=10
    ), use_container_width=True)
    
    # Tests statistiques
    with st.expander("📊 Tests Statistiques"):
        chi2_results = analyzer.test_chi_square(alignment_df)
        corr_results = analyzer.test_correlation(alignment_df)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Test du Chi²**")
            st.write(f"Statistique: {chi2_results['chi2_statistic']:.2f}")
            st.write(f"p-value: {chi2_results['p_value']:.4f}")
            st.write(f"Significatif: {'Oui ❌' if chi2_results['significant'] else 'Non ✅'}")
        
        with col2:
            st.markdown("**Corrélations**")
            st.write(f"Pearson: r={corr_results['pearson_r']:.3f} (p={corr_results['pearson_p']:.4f})")
            st.write(f"Spearman: ρ={corr_results['spearman_r']:.3f} (p={corr_results['spearman_p']:.4f})")


def page_about():
    """Page À propos"""
    
    st.header("📚 À propos du Projet")
    
    st.markdown("""
    ### 🎓 Contexte Académique
    
    Ce projet a été développé dans le cadre de l'ISSEA Yaoundé pour automatiser l'analyse 
    des finances publiques du Cameroun en utilisant les technologies de Deep Learning.
    
    ### 🧠 Concepts Clés
    
    #### 1. Transformers et Auto-attention
    Les modèles Transformers (CamemBERT) utilisent un mécanisme d'auto-attention qui permet 
    de créer des représentations contextuelles du texte. Contrairement aux RNN/LSTM, ils 
    analysent l'intégralité du document simultanément.
    
    #### 2. Embeddings Sémantiques
    Les word/sentence embeddings placent le texte dans un espace vectoriel continu où 
    la distance géométrique reflète la proximité sémantique. Cela permet de mesurer 
    mathématiquement la similarité entre deux textes.
    
    #### 3. Classification Zero-shot
    Le modèle peut classer des textes dans des catégories qu'il n'a pas explicitement 
    vues durant l'entraînement, grâce à sa compréhension générale du français.
    
    ### 🛠️ Architecture Technique
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **Modèles NLP**
        - CamemBERT (base)
        - Sentence-CamemBERT
        - PyTorch
        - Hugging Face Transformers
        """)
    
    with col2:
        st.markdown("""
        **Analyse & Visualisation**
        - Scikit-learn
        - SciPy
        - Plotly
        - Streamlit
        """)
    
    st.markdown("""
    ### 📊 Métriques d'Évaluation
    
    - **F1-Score**: Mesure la précision de la classification (objectif: >0.85)
    - **Similarité Cosinus**: Quantifie le glissement sémantique
    - **Tests Statistiques**: Chi², corrélations pour valider l'alignement
    
    ### 📖 Références
    
    - [CamemBERT](https://camembert-model.fr/)
    - [Sentence-Transformers](https://www.sbert.net/)
    - [Stratégie Nationale de Développement (SND30)](https://www.snd30.cm/)
    
    ### 👨‍💻 Auteur
    
    Projet réalisé pour l'ISSEA Yaoundé - 2025
    """)


if __name__ == "__main__":
    main()
