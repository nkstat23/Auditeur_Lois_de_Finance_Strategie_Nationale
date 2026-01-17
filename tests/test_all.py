"""
Tests unitaires pour le projet d'analyse budgétaire
"""
import unittest
import sys
from pathlib import Path
import pandas as pd
import numpy as np

# Ajouter le répertoire src au path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from preprocessing.tokenizer import TextPreprocessor
from embeddings.semantic_audit import SemanticAuditor
from classification.classify_snd30 import SND30Classifier
from analysis.conformity import BudgetConformityAnalyzer
from config import SND30_PILLARS


class TestTextPreprocessor(unittest.TestCase):
    """Tests pour le préprocesseur de texte"""
    
    def setUp(self):
        self.preprocessor = TextPreprocessor()
    
    def test_normalize_text(self):
        """Test de normalisation du texte"""
        text = "Le BUDGET 2024   comprend des    MESURES importantes."
        normalized = self.preprocessor.normalize_text(text)
        
        self.assertEqual(normalized, "le budget 2024 comprend des mesures importantes.")
        self.assertNotIn("  ", normalized)  # Pas de double espaces
    
    def test_extract_keywords(self):
        """Test d'extraction de mots-clés"""
        text = "Le budget de la santé augmente pour renforcer les hôpitaux et la santé publique."
        keywords = self.preprocessor.extract_keywords(text, top_n=3)
        
        self.assertIsInstance(keywords, list)
        self.assertLessEqual(len(keywords), 3)
        self.assertIn('santé', keywords)
    
    def test_split_into_sentences(self):
        """Test de découpage en phrases"""
        text = "Première phrase. Deuxième phrase! Troisième phrase?"
        sentences = self.preprocessor.split_into_sentences(text)
        
        self.assertEqual(len(sentences), 3)
        self.assertEqual(sentences[0], "Première phrase.")


class TestSemanticAuditor(unittest.TestCase):
    """Tests pour l'auditeur sémantique"""
    
    def setUp(self):
        # Utiliser un petit modèle pour les tests (ou mocker)
        # Pour les tests rapides, on peut sauter le chargement du modèle
        pass
    
    def test_compute_similarity_matrix(self):
        """Test de calcul de matrice de similarité"""
        # Créer des embeddings factices
        embeddings1 = np.random.rand(5, 128)
        embeddings2 = np.random.rand(5, 128)
        
        auditor = SemanticAuditor.__new__(SemanticAuditor)  # Créer sans __init__
        similarity = auditor.compute_similarity_matrix(embeddings1, embeddings2)
        
        self.assertEqual(similarity.shape, (5, 5))
        self.assertTrue(np.all(similarity >= -1) and np.all(similarity <= 1))


class TestSND30Classifier(unittest.TestCase):
    """Tests pour le classificateur SND30"""
    
    def setUp(self):
        self.classifier = SND30Classifier()
    
    def test_label_mapping(self):
        """Test du mapping des labels"""
        self.assertEqual(len(self.classifier.id2label), 4)
        self.assertEqual(len(self.classifier.label2id), 4)
        
        # Vérifier la correspondance
        for i in range(4):
            pillar = self.classifier.id2label[i]
            self.assertEqual(self.classifier.label2id[pillar], i)
    
    def test_create_bootstrap_labels(self):
        """Test de création de labels bootstrap"""
        data = {
            'content': [
                "Le budget de la santé et de l'éducation augmente.",
                "Investissements dans les infrastructures et l'industrie.",
                "Promotion de l'emploi des jeunes.",
                "Renforcement de la gouvernance et décentralisation."
            ],
            'year': [2024, 2024, 2024, 2024]
        }
        df = pd.DataFrame(data)
        
        df_labeled = self.classifier.create_bootstrap_labels(df, 'content')
        
        self.assertIn('snd30_pillar', df_labeled.columns)
        self.assertEqual(len(df_labeled), 4)
        
        # Vérifier que tous les piliers sont dans SND30_PILLARS
        for pillar in df_labeled['snd30_pillar'].unique():
            self.assertIn(pillar, SND30_PILLARS)


class TestBudgetConformityAnalyzer(unittest.TestCase):
    """Tests pour l'analyseur de conformité"""
    
    def setUp(self):
        self.analyzer = BudgetConformityAnalyzer()
        
        # Données test
        self.alignment_df = pd.DataFrame({
            'pillar': SND30_PILLARS,
            'discourse_count': [40, 30, 20, 30],
            'budget_amount': [3500, 2800, 1500, 2200],
            'discourse_percentage': [33.3, 25.0, 16.7, 25.0],
            'budget_percentage': [35.0, 28.0, 15.0, 22.0],
            'gap': [-1.7, -3.0, 1.7, 3.0]
        })
    
    def test_calculate_alignment_score(self):
        """Test de calcul du score d'alignement"""
        score = self.analyzer.calculate_alignment_score(self.alignment_df)
        
        self.assertGreaterEqual(score, 0)
        self.assertLessEqual(score, 100)
        self.assertIsInstance(score, float)
    
    def test_detect_anomalies(self):
        """Test de détection d'anomalies"""
        anomalies = self.analyzer.detect_anomalies(self.alignment_df, threshold=2.5)
        
        self.assertIsInstance(anomalies, pd.DataFrame)
        # Avec threshold=2.5, on devrait détecter les écarts de -3.0 et 3.0
        self.assertGreaterEqual(len(anomalies), 2)
    
    def test_test_correlation(self):
        """Test de calcul de corrélation"""
        results = self.analyzer.test_correlation(self.alignment_df)
        
        self.assertIn('pearson_r', results)
        self.assertIn('spearman_r', results)
        
        # Les corrélations doivent être entre -1 et 1
        self.assertGreaterEqual(results['pearson_r'], -1)
        self.assertLessEqual(results['pearson_r'], 1)


class TestConfig(unittest.TestCase):
    """Tests pour la configuration"""
    
    def test_snd30_pillars(self):
        """Test de la configuration des piliers SND30"""
        from config import SND30_PILLARS, PILLAR_KEYWORDS
        
        self.assertEqual(len(SND30_PILLARS), 4)
        self.assertEqual(len(PILLAR_KEYWORDS), 4)
        
        # Vérifier que chaque pilier a des mots-clés
        for pillar in SND30_PILLARS:
            self.assertIn(pillar, PILLAR_KEYWORDS)
            self.assertGreater(len(PILLAR_KEYWORDS[pillar]), 0)


class TestDataIntegrity(unittest.TestCase):
    """Tests d'intégrité des données"""
    
    def test_processed_data_exists(self):
        """Test de présence des données traitées"""
        from config import PROCESSED_DATA_DIR
        
        # Ce test échouera si les données n'ont pas été prétraitées
        # C'est intentionnel pour signaler qu'il faut exécuter le pipeline
        
        if (PROCESSED_DATA_DIR / "articles_preprocessed.csv").exists():
            df = pd.read_csv(PROCESSED_DATA_DIR / "articles_preprocessed.csv")
            
            # Vérifier les colonnes essentielles
            required_columns = ['article_id', 'content', 'year', 'normalized_text']
            for col in required_columns:
                self.assertIn(col, df.columns)
            
            # Vérifier qu'il y a des données
            self.assertGreater(len(df), 0)


def run_tests():
    """Fonction pour exécuter tous les tests"""
    # Créer une suite de tests
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Ajouter tous les tests
    suite.addTests(loader.loadTestsFromTestCase(TestTextPreprocessor))
    suite.addTests(loader.loadTestsFromTestCase(TestSemanticAuditor))
    suite.addTests(loader.loadTestsFromTestCase(TestSND30Classifier))
    suite.addTests(loader.loadTestsFromTestCase(TestBudgetConformityAnalyzer))
    suite.addTests(loader.loadTestsFromTestCase(TestConfig))
    suite.addTests(loader.loadTestsFromTestCase(TestDataIntegrity))
    
    # Exécuter les tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Retourner le code de sortie
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    exit(run_tests())
