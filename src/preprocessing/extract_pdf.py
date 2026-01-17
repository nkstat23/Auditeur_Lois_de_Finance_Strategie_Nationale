"""
Module d'extraction et de prétraitement des PDFs de Lois de Finances
"""
import re
import logging
from pathlib import Path
from typing import List, Dict, Tuple
import pdfplumber
import pandas as pd
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PDFExtractor:
    """Extracteur de texte depuis les PDFs des Lois de Finances"""
    
    def __init__(self):
        self.text_data = []
        self.tables_data = []
    
    def extract_text_from_pdf(self, pdf_path: Path) -> str:
        """
        Extrait le texte complet d'un PDF
        
        Args:
            pdf_path: Chemin vers le fichier PDF
            
        Returns:
            Texte extrait
        """
        text = ""
        try:
            with pdfplumber.open(pdf_path) as pdf:
                logger.info(f"Extraction de {pdf_path.name} ({len(pdf.pages)} pages)")
                for page in tqdm(pdf.pages, desc="Pages"):
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
        except Exception as e:
            logger.error(f"Erreur lors de l'extraction de {pdf_path}: {e}")
        
        return text
    
    def extract_tables_from_pdf(self, pdf_path: Path) -> List[pd.DataFrame]:
        """
        Extrait les tableaux d'un PDF (Budget d'Investissement Public)
        
        Args:
            pdf_path: Chemin vers le fichier PDF
            
        Returns:
            Liste de DataFrames contenant les tableaux
        """
        tables = []
        try:
            with pdfplumber.open(pdf_path) as pdf:
                logger.info(f"Extraction des tableaux de {pdf_path.name}")
                for page_num, page in enumerate(tqdm(pdf.pages, desc="Tableaux"), 1):
                    page_tables = page.extract_tables()
                    for table in page_tables:
                        if table and len(table) > 1:  # Au moins un header et une ligne
                            df = pd.DataFrame(table[1:], columns=table[0])
                            df['page'] = page_num
                            df['source'] = pdf_path.name
                            tables.append(df)
        except Exception as e:
            logger.error(f"Erreur lors de l'extraction des tableaux de {pdf_path}: {e}")
        
        return tables
    
    def split_into_articles(self, text: str) -> List[Dict[str, str]]:
        """
        Découpe le texte en articles de loi
        
        Args:
            text: Texte complet de la loi
            
        Returns:
            Liste de dictionnaires {article_id, content}
        """
        # Pattern pour détecter les articles (ex: "Article 1er", "Article 2", etc.)
        article_pattern = r'(?:Article|ARTICLE)\s+(\d+(?:er|ème)?\.?)'
        
        articles = []
        splits = re.split(article_pattern, text)
        
        # Le premier élément est le préambule (avant le premier article)
        if splits[0].strip():
            articles.append({
                'article_id': 'Préambule',
                'content': splits[0].strip()
            })
        
        # Les articles sont aux indices impairs (numéro) et pairs (contenu)
        for i in range(1, len(splits), 2):
            if i + 1 < len(splits):
                article_num = splits[i].strip()
                article_content = splits[i + 1].strip()
                articles.append({
                    'article_id': f'Article {article_num}',
                    'content': article_content
                })
        
        logger.info(f"{len(articles)} articles extraits")
        return articles
    
    def clean_text(self, text: str) -> str:
        """
        Nettoie le texte extrait
        
        Args:
            text: Texte brut
            
        Returns:
            Texte nettoyé
        """
        # Supprimer les sauts de ligne multiples
        text = re.sub(r'\n+', '\n', text)
        
        # Supprimer les espaces multiples
        text = re.sub(r'\s+', ' ', text)
        
        # Supprimer les numéros de page isolés
        text = re.sub(r'\n\d+\n', '\n', text)
        
        # Normaliser les apostrophes
        text = text.replace("'", "'")
        
        return text.strip()
    
    def extract_budget_lines(self, tables: List[pd.DataFrame]) -> pd.DataFrame:
        """
        Extrait et consolide les lignes budgétaires depuis les tableaux
        
        Args:
            tables: Liste de DataFrames de tableaux
            
        Returns:
            DataFrame consolidé des lignes budgétaires
        """
        if not tables:
            return pd.DataFrame()
        
        # Concaténer tous les tableaux
        all_data = pd.concat(tables, ignore_index=True)
        
        # Identifier les colonnes pertinentes (peut varier selon le format)
        # Colonnes typiques: Programme/Projet, Ministère, Montant, etc.
        
        logger.info(f"Colonnes détectées: {all_data.columns.tolist()}")
        
        return all_data
    
    def process_pdf(self, pdf_path: Path, year: int) -> Tuple[List[Dict], pd.DataFrame]:
        """
        Pipeline complet de traitement d'un PDF
        
        Args:
            pdf_path: Chemin vers le PDF
            year: Année de la loi de finances
            
        Returns:
            (articles, budget_data)
        """
        logger.info(f"=== Traitement de la Loi de Finances {year} ===")
        
        # Extraction du texte
        raw_text = self.extract_text_from_pdf(pdf_path)
        clean_text = self.clean_text(raw_text)
        
        # Découpage en articles
        articles = self.split_into_articles(clean_text)
        for article in articles:
            article['year'] = year
        
        # Extraction des tableaux budgétaires
        tables = self.extract_tables_from_pdf(pdf_path)
        budget_df = self.extract_budget_lines(tables)
        if not budget_df.empty:
            budget_df['year'] = year
        
        return articles, budget_df


def main():
    """Fonction principale pour tester l'extraction"""
    from config import RAW_DATA_DIR, PROCESSED_DATA_DIR
    
    extractor = PDFExtractor()
    
    # Rechercher les PDFs dans le répertoire raw
    pdf_files = list(RAW_DATA_DIR.glob("*.pdf"))
    
    if not pdf_files:
        logger.warning(f"Aucun PDF trouvé dans {RAW_DATA_DIR}")
        logger.info("Veuillez placer les PDFs des Lois de Finances dans data/raw/")
        return
    
    all_articles = []
    all_budgets = []
    
    for pdf_file in pdf_files:
        # Extraire l'année du nom de fichier (ex: "LF_2024.pdf")
        year_match = re.search(r'20\d{2}', pdf_file.stem)
        year = int(year_match.group()) if year_match else 2024
        
        articles, budget_df = extractor.process_pdf(pdf_file, year)
        all_articles.extend(articles)
        if not budget_df.empty:
            all_budgets.append(budget_df)
    
    # Sauvegarder les articles
    articles_df = pd.DataFrame(all_articles)
    output_path = PROCESSED_DATA_DIR / "articles_lf.csv"
    articles_df.to_csv(output_path, index=False, encoding='utf-8')
    logger.info(f"Articles sauvegardés dans {output_path}")
    
    # Sauvegarder les données budgétaires
    if all_budgets:
        budget_df = pd.concat(all_budgets, ignore_index=True)
        budget_path = PROCESSED_DATA_DIR / "budget_bip.csv"
        budget_df.to_csv(budget_path, index=False, encoding='utf-8')
        logger.info(f"Données budgétaires sauvegardées dans {budget_path}")


if __name__ == "__main__":
    main()
