# Projet d'Analyse des Finances Publiques du Cameroun par Deep Learning

## 🎯 Résumé Exécutif

Ce projet révolutionnaire utilise l'Intelligence Artificielle (Deep Learning) pour automatiser l'analyse des Lois de Finances du Cameroun. Il permet de :

1. **Mesurer objectivement** le glissement sémantique entre les budgets de différentes années
2. **Classifier automatiquement** les dépenses selon les 4 piliers de la SND30
3. **Vérifier mathématiquement** l'alignement entre discours budgétaire et allocations réelles

## 🏛️ Contexte et Enjeux

### Problématique
L'analyse manuelle des Lois de Finances est :
- **Chronophage** : Des centaines de pages à lire et comparer
- **Subjective** : Dépendante de l'interprétation de l'analyste
- **Non-systématique** : Difficile de comparer plusieurs années de manière cohérente

### Solution Proposée
Utiliser les **Transformers** (architecture de pointe en NLP) pour :
- Extraire automatiquement le sens des textes budgétaires
- Comparer mathématiquement les priorités entre années
- Détecter les incohérences discours/budget

## 🧠 Concepts Scientifiques Clés

### 1. Architecture Transformer (CamemBERT)

**Pourquoi c'est révolutionnaire** :
- Les modèles traditionnels (RNN, LSTM) lisent le texte séquentiellement et "oublient" le début
- Les **Transformers** utilisent l'**auto-attention** pour regarder tout le document en même temps
- CamemBERT est un BERT spécialement entraîné sur 138 Go de textes français

**Mécanisme d'auto-attention** :
```
"Le budget de la santé augmente."
      ↓
CamemBERT comprend que "budget" et "santé" sont liés contextuellement
      ↓
Génère une représentation vectorielle contextuelle
```

### 2. Embeddings Sémantiques

**Principe** :
- Chaque mot/phrase est transformé en un vecteur de nombres (ex: 768 dimensions)
- La **distance géométrique** entre vecteurs = proximité sémantique
- Exemple : distance("santé", "hôpital") < distance("santé", "route")

**Application** :
```python
# Similarité cosinus entre deux articles
Article 2024: "Renforcer la santé publique"  → vecteur A
Article 2025: "Améliorer les hôpitaux"       → vecteur B

Similarité = cos(A, B) = 0.85  # Très similaire (même thème)
```

### 3. Classification Zero-shot

**Avantage** :
- Le modèle peut classer dans des catégories qu'il n'a jamais vues explicitement
- S'appuie sur sa compréhension générale du français (entraîné sur des milliards de mots)
- Pas besoin de milliers d'exemples annotés manuellement

## 📊 Méthodologie

### Pipeline Complet

```
┌─────────────────┐
│   PDFs bruts    │  Lois de Finances 2024, 2025
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   Extraction    │  pdfplumber → texte + tableaux
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Prétraitement   │  Tokenisation CamemBERT
└────────┬────────┘
         │
         ├──────────────────────┐
         │                      │
         ▼                      ▼
┌──────────────┐    ┌──────────────────┐
│ Audit        │    │ Classification   │
│ Sémantique   │    │ SND30            │
└──────┬───────┘    └────────┬─────────┘
       │                     │
       │    ┌────────────────┘
       │    │
       ▼    ▼
┌──────────────────┐
│ Analyse de       │
│ Conformité       │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Dashboard       │  Visualisations interactives
│  Streamlit       │
└──────────────────┘
```

### Indicateurs Produits

#### 1. Baromètre de Glissement Sémantique
- **Métrique** : Similarité cosinus moyenne entre LF[n] et LF[n+1]
- **Interprétation** :
  - \> 0.80 : Continuité forte
  - 0.60-0.80 : Évolution modérée
  - < 0.60 : Rupture stratégique

#### 2. F1-Score de Classification
- **Métrique** : Précision et rappel combinés pour la classification SND30
- **Objectif** : > 0.85
- **Signification** : Le modèle classe correctement 85%+ des articles

#### 3. Score d'Alignement Discours-Budget
- **Métrique** : 100 - √(MSE des écarts % par pilier)
- **Interprétation** :
  - \> 80 : Excellente cohérence
  - 60-80 : Cohérence acceptable
  - < 60 : Incohérences significatives

## 🛠️ Stack Technique Justifiée

| Composant | Technologie | Justification |
|-----------|-------------|---------------|
| **Modèle NLP** | CamemBERT | Meilleur BERT français, 138 Go d'entraînement |
| **Embeddings** | Sentence-BERT | Optimisé pour comparer des phrases entières |
| **Framework DL** | PyTorch | Flexibilité et performance, standard académique |
| **Fine-tuning** | Hugging Face Transformers | API simple, 100K+ modèles pré-entraînés |
| **Analyse stat** | Scikit-learn + SciPy | Tests statistiques rigoureux (Chi², corrélations) |
| **Visualisation** | Plotly | Graphiques interactifs professionnels |
| **Interface** | Streamlit | Dashboard rapide, pythonicque |

## 📈 Résultats Attendus

### Livrables Concrets

1. **Rapport d'Audit Sémantique** (CSV + HTML)
   - Matrice de similarité article par article
   - Identification des articles modifiés significativement
   - Score de drift global et par pilier

2. **Modèle de Classification SND30** (PyTorch)
   - Précision > 85%
   - Exportable et réutilisable pour futures Lois de Finances
   - Matrice de confusion visualisée

3. **Analyse de Conformité** (Rapport TXT + Visualisations)
   - Tests statistiques (Chi², Pearson, Spearman)
   - Identification des anomalies (écarts > 15%)
   - Score d'alignement global 0-100

4. **Dashboard Interactif** (Application Web)
   - 5 pages de navigation
   - Baromètre en temps réel
   - Cartes de chaleur, graphiques en barres, etc.

### Cas d'Usage Opérationnels

#### Scénario 1 : Vérification de Cohérence
**Question** : Le nouveau gouvernement respecte-t-il ses promesses budgétaires ?

**Réponse du Système** :
```
Pilier "Capital Humain" :
- Discours : 35% des articles (↑10% vs 2024)
- Budget : 22% des allocations (↓3% vs 2024)
→ Écart : +13% (ANOMALIE détectée)
→ Conclusion : Rhétorique forte mais allocations insuffisantes
```

#### Scénario 2 : Détection de Tendances
**Question** : Quels sont les thèmes émergents dans le budget 2025 ?

**Réponse du Système** :
```
Clustering K-means (10 thèmes) :
Nouveau thème détecté : "Transition énergétique"
- Absent en 2024 (0 mentions)
- Présent en 2025 (18 articles, 7% du discours)
- Mots-clés : renouvelable, solaire, énergie verte
```

## 🎓 Validité Scientifique

### Fondements Théoriques

1. **Traitement du Langage Naturel** : Chomsky (linguistique formelle) → Distributional semantics (Harris, 1954) → Word embeddings (Mikolov, 2013) → Transformers (Vaswani et al., 2017)

2. **Deep Learning** : Universal approximation theorem → Backpropagation → Attention mechanisms

3. **Tests Statistiques** : Chi² de Pearson (indépendance) → Corrélations (Pearson pour linéaire, Spearman pour monotone)

### Reproductibilité

- **Seed fixé** : `RANDOM_SEED = 42` dans config.py
- **Versions figées** : requirements.txt avec versions exactes
- **Hyperparamètres documentés** : learning_rate=2e-5, batch_size=16, epochs=3

### Limitations Connues

1. **Qualité des PDFs** : Si scannés (images), nécessite OCR préalable
2. **Taille du corpus** : Performances optimales avec ≥ 200 articles par pilier
3. **Contexte camerounais** : CamemBERT entraîné sur textes français généraux, pas spécifiquement Afrique francophone
4. **Tableaux complexes** : Extraction parfaite nécessite PDFs bien structurés

## 🚀 Extensions Futures

### Phase 2 (Court terme)
- Analyse multi-années (5-10 ans) pour tendances long terme
- Intégration données macro-économiques (PIB, inflation)
- Alertes automatiques en cas d'écarts anormaux

### Phase 3 (Moyen terme)
- Fine-tuning sur corpus budgétaire camerounais spécifique
- Extension à d'autres pays d'Afrique francophone
- API REST pour intégration dans systèmes existants

### Phase 4 (Long terme)
- Analyse prédictive (prévoir allocations futures)
- Recommandations automatiques d'optimisation budgétaire
- Système multi-modal (texte + données numériques + graphiques)

## 👨‍🎓 Impact Académique et Pratique

### Contribution Scientifique
- Première application de CamemBERT à l'analyse budgétaire africaine
- Méthodologie reproductible pour d'autres domaines (éducation, santé)
- Dataset annoté (si publié) pour futures recherches

### Valeur Ajoutée pour l'ISSEA
- Démonstration concrète du potentiel de l'IA pour la statistique publique
- Outil opérationnel transférable aux institutions camerounaises
- Publication potentielle dans revue académique (ex: *African Journal of Applied Statistics*)

### Utilité pour les Décideurs
- **Transparence** : Mesures objectives, difficiles à contester
- **Rapidité** : Analyse en heures au lieu de semaines
- **Exhaustivité** : Aucun article n'est oublié

## 📚 Références Clés

1. Martin, L. et al. (2020). **CamemBERT: a Tasty French Language Model**. ACL 2020.
2. Vaswani, A. et al. (2017). **Attention Is All You Need**. NeurIPS 2017.
3. Devlin, J. et al. (2019). **BERT: Pre-training of Deep Bidirectional Transformers**. NAACL 2019.
4. Reimers, N. & Gurevych, I. (2019). **Sentence-BERT**. EMNLP 2019.

---

**Projet réalisé pour l'ISSEA Yaoundé - 2025**

*"Automatiser l'analyse budgétaire pour renforcer la transparence des finances publiques"*
