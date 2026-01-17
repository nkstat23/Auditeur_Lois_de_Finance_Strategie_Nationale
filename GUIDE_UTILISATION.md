# Guide d'Utilisation Complet
## Analyse des Finances Publiques du Cameroun par NLP

Ce guide vous accompagne étape par étape dans l'utilisation du projet d'analyse budgétaire.

---

## 📋 Table des Matières

1. [Installation](#installation)
2. [Préparation des Données](#préparation-des-données)
3. [Pipeline d'Analyse](#pipeline-danalyse)
4. [Utilisation du Dashboard](#utilisation-du-dashboard)
5. [Interprétation des Résultats](#interprétation-des-résultats)
6. [Dépannage](#dépannage)

---

## 1. Installation

### Prérequis

- Python 3.8 ou supérieur
- 8 GB RAM minimum (16 GB recommandé)
- 5 GB d'espace disque
- Connexion Internet (pour télécharger les modèles)

### Installation des Dépendances

```bash
# 1. Cloner/télécharger le projet
cd cameroun_budget_nlp

# 2. Créer un environnement virtuel
python -m venv venv

# 3. Activer l'environnement
# Sur Linux/Mac:
source venv/bin/activate
# Sur Windows:
venv\Scripts\activate

# 4. Installer les dépendances
pip install --upgrade pip
pip install -r requirements.txt

# 5. Télécharger les modèles NLP
python src/download_models.py
```

**Note**: Le téléchargement des modèles peut prendre 10-30 minutes selon votre connexion.

---

## 2. Préparation des Données

### Structure des Données

Placez vos fichiers PDF dans le répertoire approprié :

```
data/
├── raw/
│   ├── LF_2024.pdf          # Loi de Finances 2024
│   ├── LF_2025.pdf          # Loi de Finances 2025
│   └── BIP_2024.pdf         # Budget d'Investissement Public (optionnel)
└── processed/               # Sera rempli automatiquement
```

### Format des PDFs

Les PDFs doivent contenir :
- **Lois de Finances** : Texte structuré en articles
- **BIP** : Tableaux avec colonnes (Programme, Ministère, Montant, etc.)

### Extraction et Prétraitement

```bash
# Étape 1: Extraire le texte des PDFs
python src/preprocessing/extract_pdf.py

# Résultat attendu:
# - data/processed/articles_lf.csv
# - data/processed/budget_bip.csv

# Étape 2: Tokeniser et normaliser
python src/preprocessing/tokenizer.py

# Résultat attendu:
# - data/processed/articles_preprocessed.csv
```

**Vérification**: Les fichiers CSV doivent contenir :
- `articles_lf.csv` : colonnes [article_id, content, year]
- `articles_preprocessed.csv` : colonnes supplémentaires [normalized_text, keywords, num_tokens]

---

## 3. Pipeline d'Analyse

### A. Audit Sémantique (Comparaison des Années)

```bash
python src/embeddings/semantic_audit.py
```

**Ce que fait ce script** :
1. Encode tous les articles en vecteurs sémantiques (embeddings)
2. Calcule la matrice de similarité cosinus entre 2024 et 2025
3. Identifie les articles avec des changements significatifs
4. Génère des visualisations

**Résultats** (dans `outputs/`) :
- `comparison_2024_vs_2025.csv` : Tableau de correspondances
- `similarity_heatmap.html` : Carte de chaleur interactive
- `semantic_drift.html` : Évolution du glissement sémantique

**Interprétation** :
- Similarité > 0.8 : Très similaire (pas de changement majeur)
- Similarité 0.5-0.8 : Changement modéré
- Similarité < 0.5 : Changement significatif

### B. Classification SND30

```bash
python src/classification/classify_snd30.py
```

**Ce que fait ce script** :
1. Crée des labels initiaux via mots-clés (bootstrap)
2. Entraîne CamemBERT pour la classification fine
3. Classe tous les articles dans les 4 piliers SND30
4. Évalue les performances (F1-score)

**Résultats** :
- `models/camembert_snd30/` : Modèle entraîné
- `outputs/confusion_matrix.html` : Matrice de confusion
- `outputs/classification_results.csv` : Prédictions détaillées

**Métriques Attendues** :
- F1-Score > 0.85 : Excellent
- F1-Score 0.70-0.85 : Bon
- F1-Score < 0.70 : À améliorer (besoin de plus de données d'entraînement)

### C. Analyse de Conformité

```bash
python src/analysis/conformity.py
```

**Ce que fait ce script** :
1. Aligne le discours (nombre d'articles) et le budget (montants)
2. Effectue des tests statistiques (Chi², corrélations)
3. Calcule un score d'alignement global
4. Détecte les anomalies (écarts significatifs)

**Résultats** :
- `outputs/conformity_report.txt` : Rapport textuel complet
- `outputs/alignment_chart.html` : Graphique de comparaison
- `outputs/gap_heatmap.html` : Carte des écarts

**Interprétation** :
- Score d'alignement > 80 : Excellente cohérence
- Score 60-80 : Cohérence acceptable
- Score < 60 : Incohérences à investiguer

---

## 4. Utilisation du Dashboard

Le dashboard Streamlit offre une interface interactive pour visualiser tous les résultats.

### Lancement

```bash
streamlit run dashboard/app.py
```

Le dashboard s'ouvrira automatiquement dans votre navigateur à l'adresse : `http://localhost:8501`

### Navigation

Le dashboard comporte 5 pages :

#### 1. 🏠 Accueil
- Vue d'ensemble du projet
- Statut des données chargées
- Métriques clés globales

#### 2. 📈 Baromètre Sémantique
- **Objectif** : Mesurer le glissement sémantique entre deux années
- **Usage** :
  1. Sélectionner deux années (ex: 2024 vs 2025)
  2. Cliquer sur "Lancer l'Analyse"
  3. Observer la matrice de similarité et les articles modifiés
- **Indicateurs** :
  - Score de drift élevé (>30%) → Changement de priorités important
  - Score de drift faible (<15%) → Continuité politique

#### 3. 🎯 Classification SND30
- **Objectif** : Voir la répartition des articles par pilier
- **Informations** :
  - Graphique en barres de distribution
  - Exemples d'articles classifiés
  - Métriques de confiance du modèle

#### 4. 📊 Analyse de Conformité
- **Objectif** : Vérifier l'alignement discours/budget
- **Éléments clés** :
  - **Jauge d'alignement** : Score global 0-100
  - **Graphique comparatif** : Discours vs Budget par pilier
  - **Carte des écarts** : Identification visuelle des déséquilibres
  - **Tests statistiques** : Validation mathématique

#### 5. 📚 À propos
- Concepts théoriques du projet
- Architecture technique
- Références et documentation

---

## 5. Interprétation des Résultats

### Scénarios Typiques

#### Scénario 1 : Continuité Budgétaire
```
Similarité 2024-2025 : 0.85
Score d'alignement : 82/100
Drift : Faible
```
**Interprétation** : Les priorités budgétaires sont restées stables. Le discours est en phase avec les allocations.

#### Scénario 2 : Réorientation Stratégique
```
Similarité 2024-2025 : 0.45
Score d'alignement : 65/100
Drift : Élevé sur "Développement du capital humain"
```
**Interprétation** : Changement de cap politique. Vérifier si le budget suit le nouveau discours.

#### Scénario 3 : Incohérence Discours-Budget
```
Similarité : 0.75 (modérée)
Score d'alignement : 48/100
Anomalie : "Emploi" sur-représenté dans le discours (+20%) mais sous-financé (-15%)
```
**Interprétation** : Décalage entre rhétorique et allocations réelles. À investiguer.

### Que Faire en Cas d'Anomalie ?

1. **Vérifier les données sources** : S'assurer que les PDFs sont complets
2. **Examiner les articles concernés** : Lire manuellement les textes à fort écart
3. **Contextualiser** : Certains piliers peuvent être financés par d'autres mécanismes
4. **Affiner la classification** : Améliorer les mots-clés ou réentraîner le modèle

---

## 6. Dépannage

### Problème 1 : Erreur lors du téléchargement des modèles

```
ConnectionError: Failed to download model
```

**Solution** :
```bash
# Téléchargement manuel
pip install --upgrade transformers sentence-transformers
python -c "from transformers import CamembertTokenizer; CamembertTokenizer.from_pretrained('camembert/camembert-base')"
```

### Problème 2 : Mémoire insuffisante

```
RuntimeError: CUDA out of memory
```

**Solution** :
- Réduire `BATCH_SIZE` dans `src/config.py` (ex: de 16 à 8)
- Utiliser CPU au lieu de GPU (plus lent mais fonctionne)

### Problème 3 : PDFs mal extraits

**Symptômes** : Tableaux vides, texte manquant

**Solutions** :
1. Vérifier que les PDFs ne sont pas scannés (images)
2. Si scannés, utiliser un OCR d'abord (ex: Tesseract)
3. Ajuster les paramètres de `pdfplumber` dans `extract_pdf.py`

### Problème 4 : F1-Score trop faible (<0.60)

**Causes possibles** :
- Pas assez de données d'entraînement
- Mots-clés bootstrap inadaptés
- Déséquilibre des classes

**Solutions** :
1. Enrichir `PILLAR_KEYWORDS` dans `config.py`
2. Annoter manuellement 50-100 articles par pilier
3. Utiliser des techniques de data augmentation

### Problème 5 : Dashboard ne charge pas les données

**Vérification** :
```bash
ls data/processed/
# Doit contenir : articles_preprocessed.csv
```

Si le fichier n'existe pas, relancer le prétraitement.

---

## 📞 Support

Pour toute question ou problème :

1. **Consulter les logs** : Tous les scripts génèrent des logs détaillés
2. **Vérifier les fichiers de sortie** : Les résultats intermédiaires dans `outputs/`
3. **Notebook d'exploration** : `notebooks/exploration.ipynb` pour des tests rapides

---

## 🎯 Checklist de Déploiement

Avant de présenter les résultats :

- [ ] Données extraites et prétraitées correctement
- [ ] Modèles téléchargés et fonctionnels
- [ ] Au moins 2 années de données pour la comparaison
- [ ] Classification avec F1-Score > 0.75
- [ ] Dashboard Streamlit opérationnel
- [ ] Visualisations générées dans `outputs/`
- [ ] Rapport de conformité généré et relu

---

## 📈 Améliorations Futures

1. **Fine-tuning** : Entraîner CamemBERT sur un corpus budgétaire spécifique
2. **Analyse temporelle** : Étendre à 5-10 ans pour détecter les tendances long terme
3. **API REST** : Exposer les fonctionnalités via FastAPI pour intégration
4. **Alertes automatiques** : Notifier en cas d'écarts anormaux
5. **Analyse par secteur** : Décomposer chaque pilier en sous-secteurs (santé, éducation, etc.)

---

**Bonne analyse ! 🚀**
