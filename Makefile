# Makefile pour le projet d'Analyse Budgétaire Cameroun
# Simplifie l'exécution des tâches courantes

.PHONY: help install download-models extract preprocess classify analyze dashboard test clean

# Couleurs pour l'affichage
BLUE=\033[0;34m
GREEN=\033[0;32m
YELLOW=\033[1;33m
NC=\033[0m # No Color

help: ## Affiche ce message d'aide
	@echo "$(BLUE)═══════════════════════════════════════════════════════════$(NC)"
	@echo "$(BLUE)  Analyse Budgétaire Cameroun - Commandes Disponibles$(NC)"
	@echo "$(BLUE)═══════════════════════════════════════════════════════════$(NC)"
	@echo ""
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "$(GREEN)%-20s$(NC) %s\n", $$1, $$2}'
	@echo ""

install: ## Installe toutes les dépendances
	@echo "$(YELLOW)Installation des dépendances...$(NC)"
	pip install --upgrade pip
	pip install -r requirements.txt
	@echo "$(GREEN)✓ Installation terminée$(NC)"

download-models: ## Télécharge les modèles NLP (CamemBERT, Sentence-BERT)
	@echo "$(YELLOW)Téléchargement des modèles...$(NC)"
	python src/download_models.py
	@echo "$(GREEN)✓ Modèles téléchargés$(NC)"

extract: ## Extrait le texte des PDFs (étape 1)
	@echo "$(YELLOW)Extraction des PDFs...$(NC)"
	python src/preprocessing/extract_pdf.py
	@echo "$(GREEN)✓ Extraction terminée$(NC)"

preprocess: ## Prétraite et tokenise les textes (étape 2)
	@echo "$(YELLOW)Prétraitement des textes...$(NC)"
	python src/preprocessing/tokenizer.py
	@echo "$(GREEN)✓ Prétraitement terminé$(NC)"

semantic-audit: ## Effectue l'audit sémantique (comparaison des années)
	@echo "$(YELLOW)Audit sémantique en cours...$(NC)"
	python src/embeddings/semantic_audit.py
	@echo "$(GREEN)✓ Audit sémantique terminé$(NC)"

classify: ## Classifie les articles selon SND30 (étape 3)
	@echo "$(YELLOW)Classification SND30...$(NC)"
	python src/classification/classify_snd30.py
	@echo "$(GREEN)✓ Classification terminée$(NC)"

analyze: ## Analyse la conformité discours-budget (étape 4)
	@echo "$(YELLOW)Analyse de conformité...$(NC)"
	python src/analysis/conformity.py
	@echo "$(GREEN)✓ Analyse terminée$(NC)"

pipeline: extract preprocess semantic-audit classify analyze ## Exécute tout le pipeline d'analyse
	@echo "$(GREEN)═══════════════════════════════════════════════════════════$(NC)"
	@echo "$(GREEN)  ✓ Pipeline d'analyse complet terminé !$(NC)"
	@echo "$(GREEN)  → Résultats disponibles dans outputs/$(NC)"
	@echo "$(GREEN)═══════════════════════════════════════════════════════════$(NC)"

dashboard: ## Lance le dashboard Streamlit
	@echo "$(YELLOW)Lancement du dashboard...$(NC)"
	streamlit run dashboard/app.py

test: ## Exécute les tests unitaires
	@echo "$(YELLOW)Exécution des tests...$(NC)"
	python -m pytest tests/ -v
	@echo "$(GREEN)✓ Tests terminés$(NC)"

test-simple: ## Exécute les tests sans pytest
	@echo "$(YELLOW)Exécution des tests...$(NC)"
	python tests/test_all.py

notebook: ## Lance Jupyter pour l'exploration
	@echo "$(YELLOW)Lancement de Jupyter...$(NC)"
	jupyter notebook notebooks/exploration.ipynb

clean: ## Nettoie les fichiers temporaires
	@echo "$(YELLOW)Nettoyage...$(NC)"
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	@echo "$(GREEN)✓ Nettoyage terminé$(NC)"

clean-all: clean ## Nettoie tout (y compris les données traitées)
	@echo "$(YELLOW)Nettoyage complet (avec confirmation)...$(NC)"
	@read -p "Supprimer les données traitées ? (y/N) " confirm; \
	if [ "$$confirm" = "y" ] || [ "$$confirm" = "Y" ]; then \
		rm -rf data/processed/* || true; \
		rm -rf outputs/* || true; \
		rm -rf models/camembert_snd30 || true; \
		echo "$(GREEN)✓ Nettoyage complet terminé$(NC)"; \
	else \
		echo "$(YELLOW)Annulé$(NC)"; \
	fi

status: ## Affiche le statut du projet
	@echo "$(BLUE)═══════════════════════════════════════════════════════════$(NC)"
	@echo "$(BLUE)  Statut du Projet$(NC)"
	@echo "$(BLUE)═══════════════════════════════════════════════════════════$(NC)"
	@echo ""
	@echo "$(YELLOW)PDFs bruts:$(NC)"
	@ls -lh data/raw/*.pdf 2>/dev/null | wc -l | xargs -I {} echo "  → {} fichiers" || echo "  → Aucun fichier"
	@echo ""
	@echo "$(YELLOW)Données traitées:$(NC)"
	@ls -lh data/processed/*.csv 2>/dev/null | wc -l | xargs -I {} echo "  → {} fichiers" || echo "  → Aucun fichier"
	@echo ""
	@echo "$(YELLOW)Résultats:$(NC)"
	@ls -lh outputs/*.html 2>/dev/null | wc -l | xargs -I {} echo "  → {} visualisations" || echo "  → Aucune visualisation"
	@ls -lh outputs/*.csv 2>/dev/null | wc -l | xargs -I {} echo "  → {} rapports CSV" || echo "  → Aucun rapport"
	@echo ""
	@echo "$(YELLOW)Modèles:$(NC)"
	@if [ -d "models/camembert_snd30" ]; then \
		echo "  → $(GREEN)Modèle SND30 entraîné$(NC)"; \
	else \
		echo "  → $(YELLOW)Modèle SND30 non entraîné$(NC)"; \
	fi
	@echo ""

setup: install download-models ## Installation complète (dépendances + modèles)
	@echo "$(GREEN)═══════════════════════════════════════════════════════════$(NC)"
	@echo "$(GREEN)  ✓ Configuration terminée !$(NC)"
	@echo "$(GREEN)  → Vous pouvez maintenant placer vos PDFs dans data/raw/$(NC)"
	@echo "$(GREEN)  → Puis exécuter: make pipeline$(NC)"
	@echo "$(GREEN)═══════════════════════════════════════════════════════════$(NC)"

# Commandes de développement
dev-install: ## Installation pour développement (avec outils supplémentaires)
	@echo "$(YELLOW)Installation mode développement...$(NC)"
	pip install -r requirements.txt
	pip install jupyter ipython pytest pytest-cov black flake8
	@echo "$(GREEN)✓ Installation dev terminée$(NC)"

format: ## Formate le code avec Black
	@echo "$(YELLOW)Formatage du code...$(NC)"
	black src/ dashboard/ tests/ --line-length 100
	@echo "$(GREEN)✓ Code formaté$(NC)"

lint: ## Vérifie la qualité du code
	@echo "$(YELLOW)Vérification du code...$(NC)"
	flake8 src/ dashboard/ tests/ --max-line-length=100 --extend-ignore=E203,E266,E501,W503
	@echo "$(GREEN)✓ Vérification terminée$(NC)"

# Commandes rapides
quick-test: ## Test rapide sur données exemple
	@echo "$(YELLOW)Test rapide...$(NC)"
	python -c "from src.config import *; print('✓ Config OK')"
	@echo "$(GREEN)✓ Test rapide OK$(NC)"

info: ## Affiche les informations du système
	@echo "$(BLUE)Informations Système:$(NC)"
	@echo "Python: $$(python --version)"
	@echo "Pip: $$(pip --version)"
	@echo "PyTorch: $$(python -c 'import torch; print(torch.__version__)' 2>/dev/null || echo 'Non installé')"
	@echo "Transformers: $$(python -c 'import transformers; print(transformers.__version__)' 2>/dev/null || echo 'Non installé')"
	@echo "CUDA disponible: $$(python -c 'import torch; print(torch.cuda.is_available())' 2>/dev/null || echo 'N/A')"
