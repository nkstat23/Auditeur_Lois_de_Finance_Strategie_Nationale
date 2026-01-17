"""
Module de classification des dépenses budgétaires selon les piliers SND30
Utilise CamemBERT pour la classification de texte
"""
import logging
from typing import List, Dict, Tuple
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    CamembertForSequenceClassification,
    CamembertTokenizer,
    TrainingArguments,
    Trainer
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import plotly.figure_factory as ff
import plotly.express as px

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BudgetDataset(Dataset):
    """Dataset pour la classification budgétaire"""
    
    def __init__(self, texts: List[str], labels: List[int], tokenizer, max_length: int = 512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }


class SND30Classifier:
    """Classificateur pour les piliers SND30"""
    
    def __init__(self, model_name: str = "camembert/camembert-base", num_labels: int = 4):
        """
        Initialise le classificateur
        
        Args:
            model_name: Nom du modèle CamemBERT
            num_labels: Nombre de classes (4 piliers SND30)
        """
        self.model_name = model_name
        self.num_labels = num_labels
        
        logger.info(f"Chargement du modèle {model_name}")
        self.tokenizer = CamembertTokenizer.from_pretrained(model_name)
        self.model = CamembertForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_labels
        )
        
        # Utiliser GPU si disponible
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        logger.info(f"Utilisation du device: {self.device}")
        
        # Mapping des labels
        from config import SND30_PILLARS
        self.id2label = {i: pillar for i, pillar in enumerate(SND30_PILLARS)}
        self.label2id = {pillar: i for i, pillar in enumerate(SND30_PILLARS)}
    
    def create_bootstrap_labels(self, df: pd.DataFrame, text_column: str) -> pd.DataFrame:
        """
        Crée des labels initiaux basés sur les mots-clés (bootstrap)
        
        Args:
            df: DataFrame avec les textes
            text_column: Colonne contenant le texte
            
        Returns:
            DataFrame avec colonne 'snd30_pillar'
        """
        from config import PILLAR_KEYWORDS
        
        logger.info("Création des labels bootstrap via mots-clés...")
        
        df = df.copy()
        
        def assign_pillar(text):
            text_lower = text.lower()
            scores = {}
            
            for pillar, keywords in PILLAR_KEYWORDS.items():
                score = sum(1 for keyword in keywords if keyword in text_lower)
                scores[pillar] = score
            
            # Retourner le pilier avec le score maximum
            if max(scores.values()) > 0:
                return max(scores, key=scores.get)
            else:
                # Par défaut, attribuer au premier pilier
                return list(PILLAR_KEYWORDS.keys())[0]
        
        df['snd30_pillar'] = df[text_column].apply(assign_pillar)
        
        # Statistiques
        logger.info("Distribution des piliers (bootstrap):")
        print(df['snd30_pillar'].value_counts())
        
        return df
    
    def prepare_training_data(self, df: pd.DataFrame, text_column: str,
                             test_size: float = 0.2) -> Tuple:
        """
        Prépare les données pour l'entraînement
        
        Args:
            df: DataFrame avec textes et labels
            text_column: Colonne de texte
            test_size: Proportion du test set
            
        Returns:
            (train_dataset, test_dataset, train_texts, test_texts, train_labels, test_labels)
        """
        # Convertir les labels en IDs
        df['label_id'] = df['snd30_pillar'].map(self.label2id)
        
        # Split train/test
        train_texts, test_texts, train_labels, test_labels = train_test_split(
            df[text_column].tolist(),
            df['label_id'].tolist(),
            test_size=test_size,
            random_state=42,
            stratify=df['label_id']
        )
        
        logger.info(f"Train set: {len(train_texts)} exemples")
        logger.info(f"Test set: {len(test_texts)} exemples")
        
        # Créer les datasets
        train_dataset = BudgetDataset(train_texts, train_labels, self.tokenizer)
        test_dataset = BudgetDataset(test_texts, test_labels, self.tokenizer)
        
        return train_dataset, test_dataset, train_texts, test_texts, train_labels, test_labels
    
    def train(self, train_dataset: Dataset, eval_dataset: Dataset,
              output_dir: str, num_epochs: int = 3, batch_size: int = 16,
              learning_rate: float = 2e-5):
        """
        Entraîne le modèle
        
        Args:
            train_dataset: Dataset d'entraînement
            eval_dataset: Dataset de validation
            output_dir: Répertoire de sortie
            num_epochs: Nombre d'époques
            batch_size: Taille du batch
            learning_rate: Taux d'apprentissage
        """
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=num_epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            learning_rate=learning_rate,
            weight_decay=0.01,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            logging_dir=f"{output_dir}/logs",
            logging_steps=10,
            save_total_limit=2,
            seed=42
        )
        
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset
        )
        
        logger.info("=== Début de l'entraînement ===")
        trainer.train()
        
        # Sauvegarder le meilleur modèle
        trainer.save_model(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        logger.info(f"Modèle sauvegardé dans {output_dir}")
    
    def predict(self, texts: List[str], batch_size: int = 16) -> Tuple[List[int], List[float]]:
        """
        Prédit les classes pour une liste de textes
        
        Args:
            texts: Liste de textes
            batch_size: Taille du batch
            
        Returns:
            (predicted_labels, confidence_scores)
        """
        self.model.eval()
        
        predictions = []
        confidences = []
        
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i:i + batch_size]
                
                encodings = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors='pt'
                )
                
                encodings = {k: v.to(self.device) for k, v in encodings.items()}
                
                outputs = self.model(**encodings)
                logits = outputs.logits
                
                # Softmax pour obtenir les probabilités
                probs = torch.nn.functional.softmax(logits, dim=-1)
                
                # Prédictions
                batch_preds = torch.argmax(probs, dim=-1).cpu().numpy()
                batch_confs = torch.max(probs, dim=-1).values.cpu().numpy()
                
                predictions.extend(batch_preds.tolist())
                confidences.extend(batch_confs.tolist())
        
        return predictions, confidences
    
    def evaluate(self, test_texts: List[str], test_labels: List[int]) -> Dict:
        """
        Évalue le modèle
        
        Args:
            test_texts: Textes de test
            test_labels: Labels de test
            
        Returns:
            Dictionnaire avec métriques
        """
        logger.info("=== Évaluation du modèle ===")
        
        predictions, confidences = self.predict(test_texts)
        
        # Rapport de classification
        target_names = [self.id2label[i] for i in range(self.num_labels)]
        report = classification_report(
            test_labels,
            predictions,
            target_names=target_names,
            output_dict=True
        )
        
        # Matrice de confusion
        cm = confusion_matrix(test_labels, predictions)
        
        # Afficher les résultats
        print("\n=== Classification Report ===")
        print(classification_report(test_labels, predictions, target_names=target_names))
        
        results = {
            'predictions': predictions,
            'confidences': confidences,
            'classification_report': report,
            'confusion_matrix': cm,
            'accuracy': report['accuracy'],
            'macro_f1': report['macro avg']['f1-score'],
            'weighted_f1': report['weighted avg']['f1-score']
        }
        
        return results
    
    def visualize_confusion_matrix(self, cm: np.ndarray) -> go.Figure:
        """
        Crée une visualisation de la matrice de confusion
        
        Args:
            cm: Matrice de confusion
            
        Returns:
            Figure Plotly
        """
        labels = [self.id2label[i] for i in range(self.num_labels)]
        
        # Normaliser par ligne (rappel par classe)
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        fig = ff.create_annotated_heatmap(
            z=cm_normalized,
            x=labels,
            y=labels,
            annotation_text=cm,
            colorscale='Blues',
            showscale=True
        )
        
        fig.update_layout(
            title="Matrice de Confusion - Classification SND30",
            xaxis_title="Prédiction",
            yaxis_title="Vérité",
            width=800,
            height=700
        )
        
        return fig
    
    def classify_budget_expenses(self, df: pd.DataFrame, text_column: str) -> pd.DataFrame:
        """
        Classifie toutes les lignes budgétaires
        
        Args:
            df: DataFrame avec les dépenses
            text_column: Colonne de texte
            
        Returns:
            DataFrame avec classifications
        """
        logger.info(f"Classification de {len(df)} lignes budgétaires...")
        
        df = df.copy()
        
        predictions, confidences = self.predict(df[text_column].tolist())
        
        df['predicted_pillar_id'] = predictions
        df['predicted_pillar'] = [self.id2label[p] for p in predictions]
        df['confidence'] = confidences
        
        # Statistiques
        logger.info("Distribution des prédictions:")
        print(df['predicted_pillar'].value_counts())
        
        logger.info(f"Confiance moyenne: {df['confidence'].mean():.3f}")
        
        return df


def main():
    """Fonction principale pour entraîner et évaluer le classificateur"""
    from config import PROCESSED_DATA_DIR, MODELS_DIR, OUTPUTS_DIR
    
    # Charger les données
    articles_path = PROCESSED_DATA_DIR / "articles_preprocessed.csv"
    if not articles_path.exists():
        logger.error(f"Fichier {articles_path} introuvable")
        return
    
    df = pd.read_csv(articles_path)
    
    # Initialiser le classificateur
    classifier = SND30Classifier()
    
    # Créer les labels bootstrap
    df = classifier.create_bootstrap_labels(df, 'normalized_text')
    
    # Préparer les données
    train_dataset, test_dataset, train_texts, test_texts, train_labels, test_labels = \
        classifier.prepare_training_data(df, 'normalized_text')
    
    # Entraîner
    classifier.train(
        train_dataset,
        test_dataset,
        output_dir=str(MODELS_DIR / "camembert_snd30"),
        num_epochs=3,
        batch_size=16
    )
    
    # Évaluer
    results = classifier.evaluate(test_texts, test_labels)
    
    # Visualiser la matrice de confusion
    cm_fig = classifier.visualize_confusion_matrix(results['confusion_matrix'])
    cm_fig.write_html(OUTPUTS_DIR / "confusion_matrix.html")
    
    # Sauvegarder les résultats
    results_df = pd.DataFrame({
        'text': test_texts,
        'true_label': [classifier.id2label[l] for l in test_labels],
        'predicted_label': [classifier.id2label[p] for p in results['predictions']],
        'confidence': results['confidences']
    })
    results_df.to_csv(OUTPUTS_DIR / "classification_results.csv", index=False)
    
    logger.info(f"F1-Score (weighted): {results['weighted_f1']:.3f}")
    logger.info(f"Résultats sauvegardés dans {OUTPUTS_DIR}")


if __name__ == "__main__":
    main()
