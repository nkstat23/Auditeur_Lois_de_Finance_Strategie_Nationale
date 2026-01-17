<<<<<<< HEAD
# Analyse des Finances Publiques du Cameroun par NLP
## Projet ISSEA Yaoundé - Deep Learning pour l'Audit Budgétaire

### 📋 Vue d'ensemble
Ce projet utilise les architectures Transformers (CamemBERT) pour analyser automatiquement les Lois de Finances du Cameroun et mesurer leur alignement avec la Stratégie Nationale de Développement (SND30).

### 🎯 Objectifs

#### 1. Audit Sémantique
- Comparer les Lois de Finances 2024 vs 2025
- Mesurer le glissement sémantique via embeddings
- Quantifier les changements de priorités

#### 2. Classification Automatique
- Ranger les dépenses dans les 4 piliers SND30 :
  - Transformation structurelle de l'économie
  - Développement du capital humain
  - Promotion de l'emploi
  - Gouvernance et décentralisation

#### 3. Analyse de Conformité
- Vérifier l'alignement discours/budget
- Tests statistiques de significativité
- Clustering des thèmes émergents

### 🏗️ Architecture Technique

```
cameroun_budget_nlp/
├── data/
│   ├── raw/              # PDFs des Lois de Finances
│   └── processed/        # Données nettoyées et tokenisées
├── models/               # Modèles entraînés et checkpoints
├── notebooks/            # Jupyter notebooks pour exploration
├── src/
│   ├── preprocessing/    # Extraction PDF, nettoyage, tokenisation
│   ├── embeddings/       # Sentence-BERT, similarité cosinus
│   ├── classification/   # CamemBERT fine-tuning
│   └── analysis/         # Statistiques, clustering, tests
├── dashboard/            # Interface Streamlit
├── tests/                # Tests unitaires
└── outputs/              # Rapports, visualisations
```

### 🛠️ Stack Technique

- **NLP Framework**: Hugging Face Transformers
- **Modèle**: CamemBERT (BERT pour le français)
- **Embeddings**: Sentence-BERT
- **Deep Learning**: PyTorch
- **Visualisation**: Streamlit, Plotly
- **Analyse**: Scikit-learn, SciPy
- **PDF**: PyPDF2, pdfplumber

### 📊 Métriques de Succès

- **F1-Score** > 0.85 pour la classification SND30
- **Similarité Cosinus** pour mesurer le glissement sémantique
- **Tests statistiques** (Chi², corrélation) pour l'alignement budget/discours

### 🚀 Installation

```bash
# Créer un environnement virtuel
python -m venv venv
source venv/bin/activate  # Linux/Mac
# ou
venv\Scripts\activate  # Windows

# Installer les dépendances
pip install -r requirements.txt

# Télécharger le modèle CamemBERT
python src/download_models.py
```

### 💻 Utilisation

#### 1. Prétraitement
```bash
python src/preprocessing/extract_pdf.py --input data/raw/ --output data/processed/
```

#### 2. Audit Sémantique
```bash
python src/embeddings/semantic_audit.py --year1 2024 --year2 2025
```

#### 3. Classification
```bash
python src/classification/classify_expenses.py --input data/processed/expenses.csv
```

#### 4. Dashboard
```bash
streamlit run dashboard/app.py
```

### 📈 Fonctionnalités du Dashboard

1. **Baromètre de Glissement Sémantique**: Visualisation interactive de l'évolution des priorités
2. **Carte de Chaleur**: Alignement thèmes/budget par pilier SND30
3. **Analyse Temporelle**: Tendances sur plusieurs années
4. **Détection d'Anomalies**: Écarts significatifs discours/allocations

### 🔬 Concepts Clés

#### Transformers et Auto-attention
Les Transformers (via CamemBERT) utilisent le mécanisme d'auto-attention pour créer des représentations contextuelles. Contrairement aux RNN/LSTM, ils analysent l'intégralité du document simultanément.

#### Embeddings Sémantiques
Les word/sentence embeddings placent le texte dans un espace vectoriel où la distance géométrique reflète la proximité sémantique.

#### Zero-shot Classification
Capacité à classer des textes dans des catégories non vues durant l'entraînement, en s'appuyant sur la compréhension générale du français.

### 📝 Auteurs
Projet réalisé pour l'ISSEA Yaoundé dans le cadre de l'analyse des finances publiques par IA.

### 📄 Licence
Projet académique - ISSEA 2025
=======
# Auditeur_Lois_de_Finance_Strategie_Nationale
Ce projet révolutionnaire utilise l'Intelligence Artificielle (Deep Learning) pour automatiser l'analyse des Lois de Finances du Cameroun
>>>>>>> 126c46267cde07ebf6339e5c94fdc7c917126540
