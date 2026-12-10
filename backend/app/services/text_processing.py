"""
Text Processing Service
=======================
Handles all text cleaning, normalization, and preprocessing for project proposals.

Pipeline:
1. Clean raw input text (remove noise)
2. Normalize text (lowercase, fix encoding)
3. Remove stopwords but PRESERVE technical terms
4. Lemmatize words to their base forms
5. Extract keywords using RAKE algorithm
6. Build canonical representation for embedding

Why this pipeline?
- Raw student input may contain formatting issues, special characters, or noise
- We need a clean, consistent text representation for semantic embeddings
- Technical terminology must be preserved (e.g., 'CNN', 'LSTM', 'ResNet')
- RAKE (Rapid Automatic Keyword Extraction) identifies important multi-word phrases

Viva Explanation:
- Text preprocessing converts messy human-written text into a clean, structured
  format that an AI model can work with effectively.
- We DON'T destroy technical terms during cleaning — 'convolutional neural network'
  stays as-is because it carries important semantic meaning.
"""

import re
import socket
import string
from typing import List, Dict, Tuple, Optional

import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from rake_nltk import Rake

_FALLBACK_STOPWORDS = {
    'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from', 'has', 'he',
    'in', 'is', 'it', 'its', 'of', 'on', 'that', 'the', 'to', 'was', 'were',
    'will', 'with', 'this', 'these', 'those', 'or', 'but', 'if', 'can', 'using',
}


# ─── Ensure NLTK data is available ───
def _ensure_nltk_data():
    """Ensure required NLTK datasets are available, failing fast if offline."""
    datasets = ['punkt_tab', 'stopwords', 'wordnet', 'averaged_perceptron_tagger_eng']
    old_timeout = socket.getdefaulttimeout()
    socket.setdefaulttimeout(2.0)
    try:
        for dataset in datasets:
            try:
                prefix = 'tokenizers/' if 'punkt' in dataset else ('corpora/' if dataset in ['stopwords', 'wordnet'] else 'taggers/')
                nltk.data.find(f'{prefix}{dataset}')
            except Exception:
                try:
                    nltk.download(dataset, quiet=True, raise_on_error=False)
                except Exception:
                    pass
    finally:
        socket.setdefaulttimeout(old_timeout)

_ensure_nltk_data()



# ─── Technical terms that must NOT be removed during preprocessing ───
TECHNICAL_TERMS = {
    # AI/ML
    'ai', 'ml', 'dl', 'cnn', 'rnn', 'lstm', 'gru', 'gan', 'vae',
    'bert', 'gpt', 'transformer', 'attention', 'resnet', 'vgg',
    'yolo', 'ssd', 'rcnn', 'unet', 'autoencoder', 'diffusion',
    'reinforcement', 'supervised', 'unsupervised', 'semi-supervised',
    'transfer', 'federated', 'few-shot', 'zero-shot', 'fine-tuning',
    'embedding', 'vector', 'cosine', 'similarity', 'clustering',
    'classification', 'regression', 'segmentation', 'detection',
    'recognition', 'generation', 'prediction', 'recommendation',
    'nlp', 'ner', 'pos', 'sentiment', 'summarization', 'translation',
    'chatbot', 'llm', 'rag', 'langchain', 'huggingface',
    # Data
    'dataset', 'preprocessing', 'augmentation', 'normalization',
    'feature', 'extraction', 'selection', 'engineering',
    'overfitting', 'underfitting', 'regularization', 'dropout',
    'batch', 'epoch', 'learning-rate', 'optimizer', 'loss',
    'accuracy', 'precision', 'recall', 'f1', 'auc', 'roc',
    # Web/Software
    'api', 'rest', 'graphql', 'microservice', 'docker', 'kubernetes',
    'react', 'angular', 'vue', 'node', 'express', 'flask', 'django',
    'fastapi', 'spring', 'mongodb', 'postgresql', 'mysql', 'redis',
    'firebase', 'aws', 'azure', 'gcp', 'cloud', 'serverless',
    # IoT/Hardware
    'iot', 'raspberry', 'arduino', 'sensor', 'actuator', 'mqtt',
    'edge', 'fog', 'embedded', 'fpga', 'gpio',
    # Security
    'blockchain', 'encryption', 'authentication', 'authorization',
    'oauth', 'jwt', 'ssl', 'tls', 'firewall', 'ids', 'ips',
    'malware', 'phishing', 'vulnerability', 'penetration',
    # Computer Vision
    'image', 'video', 'opencv', 'pillow', 'mediapipe',
    'face', 'object', 'pose', 'gesture', 'ocr', 'lidar',
    # Mobile
    'android', 'ios', 'flutter', 'kotlin', 'swift',
    'react-native', 'xamarin',
    # Languages/Tools
    'python', 'java', 'javascript', 'typescript', 'c++', 'rust', 'go',
    'tensorflow', 'pytorch', 'keras', 'scikit-learn', 'pandas', 'numpy',
    'matplotlib', 'seaborn', 'plotly', 'streamlit', 'gradio',
}


class TextProcessor:
    """
    Handles text cleaning, normalization, keyword extraction, and
    canonical representation construction.
    
    Usage:
        processor = TextProcessor()
        cleaned = processor.clean_text("Some messy input...")
        keywords = processor.extract_keywords(cleaned)
        canonical = processor.build_canonical_representation(project_data)
    """

    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        try:
            self.stop_words = set(stopwords.words('english'))
        except Exception:
            self.stop_words = set(_FALLBACK_STOPWORDS)
        # Remove technical terms from stopwords so they are preserved
        self.stop_words -= TECHNICAL_TERMS
        self.rake = Rake(
            stopwords=list(self.stop_words),
            word_tokenizer=self._safe_word_tokenize,
            sentence_tokenizer=self._safe_sent_tokenize,
            min_length=1,
            max_length=4  # Allow multi-word keyphrases up to 4 words
        )

    @staticmethod
    def _safe_word_tokenize(text: str) -> List[str]:
        try:
            return word_tokenize(text)
        except Exception:
            return re.findall(r'\b[\w\-\+]+\b', text)

    @staticmethod
    def _safe_sent_tokenize(text: str) -> List[str]:
        try:
            return sent_tokenize(text)
        except Exception:
            return [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]

    def _safe_lemmatize(self, word: str) -> str:
        try:
            lemma = self.lemmatizer.lemmatize(word, pos='v')
            return self.lemmatizer.lemmatize(lemma, pos='n')
        except Exception:
            return word

    # ────────────────────────────────────────────
    # Step 1: Clean Text
    # ────────────────────────────────────────────
    def clean_text(self, text: str) -> str:
        """
        Remove noise from raw input text.
        
        Operations:
        - Strip leading/trailing whitespace
        - Remove URLs
        - Remove email addresses
        - Remove excessive special characters
        - Collapse multiple spaces/newlines
        - Fix common encoding issues
        
        Does NOT remove: technical terms, meaningful punctuation (hyphens in terms)
        """
        if not text or not text.strip():
            return ""

        # Remove URLs
        text = re.sub(r'https?://\S+|www\.\S+', '', text)

        # Remove email addresses
        text = re.sub(r'\S+@\S+\.\S+', '', text)

        # Remove HTML tags
        text = re.sub(r'<[^>]+>', '', text)

        # Fix common encoding artifacts
        text = text.replace('\u2019', "'").replace('\u2018', "'")
        text = text.replace('\u201c', '"').replace('\u201d', '"')
        text = text.replace('\u2013', '-').replace('\u2014', '-')

        # Remove bullet points and list markers
        text = re.sub(r'^[\s]*[\-\*\•\>]+\s*', '', text, flags=re.MULTILINE)

        # Remove numbering (1. 2. 3. etc.)
        text = re.sub(r'^[\s]*\d+[\.\)]+\s*', '', text, flags=re.MULTILINE)

        # Remove excessive punctuation (keep hyphens in words like 'real-time')
        text = re.sub(r'[^\w\s\-\./]', ' ', text)

        # Collapse multiple spaces and newlines
        text = re.sub(r'\s+', ' ', text)

        return text.strip()

    # ────────────────────────────────────────────
    # Step 2: Normalize Text
    # ────────────────────────────────────────────
    def normalize_text(self, text: str) -> str:
        """
        Normalize text for consistent processing.
        
        Operations:
        - Convert to lowercase
        - Lemmatize words (running → run, images → image)
        - Remove stopwords BUT preserve technical terms
        
        Why lemmatization?
        - 'detecting' and 'detection' should be treated as the same concept
        - Reduces vocabulary size without losing meaning
        - Helps matching between different phrasings of the same idea
        """
        if not text:
            return ""

        text = text.lower()
        words = self._safe_word_tokenize(text)

        normalized_words = []
        for word in words:
            # Preserve technical terms exactly as they are
            if word.lower() in TECHNICAL_TERMS:
                normalized_words.append(word.lower())
                continue

            # Skip stopwords (but not technical terms)
            if word in self.stop_words:
                continue

            # Skip very short non-technical words
            if len(word) < 2 and word not in TECHNICAL_TERMS:
                continue

            # Lemmatize
            lemma = self._safe_lemmatize(word)

            normalized_words.append(lemma)

        return ' '.join(normalized_words)

    # ────────────────────────────────────────────
    # Step 3: Extract Keywords (RAKE)
    # ────────────────────────────────────────────
    def extract_keywords(self, text: str, max_keywords: int = 20) -> List[str]:
        """
        Extract important keywords and keyphrases using RAKE.
        
        RAKE (Rapid Automatic Keyword Extraction):
        - Splits text at stopword boundaries
        - Scores candidate keywords by word frequency and co-occurrence
        - Returns ranked keyphrases
        
        Why RAKE?
        - No training data needed (unsupervised)
        - Finds multi-word technical phrases (e.g., 'convolutional neural network')
        - Fast and deterministic
        - Easy to explain in a viva
        """
        if not text or not text.strip():
            return []

        self.rake.extract_keywords_from_text(text)
        # Get ranked phrases: list of (score, phrase)
        ranked = self.rake.get_ranked_phrases_with_scores()

        keywords = []
        seen = set()

        for score, phrase in ranked:
            # Clean the phrase
            phrase = phrase.strip().lower()

            # Skip very short or very long phrases
            if len(phrase) < 2 or len(phrase.split()) > 5:
                continue

            # Skip duplicates
            if phrase in seen:
                continue

            seen.add(phrase)
            keywords.append(phrase)

            if len(keywords) >= max_keywords:
                break

        return keywords

    # ────────────────────────────────────────────
    # Step 4: Extract Technical Terms
    # ────────────────────────────────────────────
    def extract_technical_terms(self, text: str) -> List[str]:
        """
        Find known technical terms present in the text.
        These are matched against our curated TECHNICAL_TERMS set.
        """
        if not text:
            return []

        words = set(word.lower() for word in self._safe_word_tokenize(text))
        found_terms = sorted(words & TECHNICAL_TERMS)
        return found_terms

    # ────────────────────────────────────────────
    # Step 5: Split Text into Sentences
    # ────────────────────────────────────────────
    def split_sentences(self, text: str) -> List[str]:
        """Split text into individual sentences."""
        if not text:
            return []
        return self._safe_sent_tokenize(text)

    # ────────────────────────────────────────────
    # Step 6: Build Canonical Representation
    # ────────────────────────────────────────────
    def build_canonical_representation(self, project_data: Dict) -> str:
        """
        Combine important project fields into a single canonical text.
        
        This canonical representation is what gets converted to an embedding vector.
        
        Why combine fields?
        - A single embedding vector must capture the ENTIRE project meaning
        - Important fields are weighted by appearing first (title, problem)
        - Less important fields provide supporting context
        
        Field priority (most important first):
        1. Title — the core identity of the project
        2. Problem Statement — what problem is being solved
        3. Objectives — what the project aims to achieve
        4. Description — detailed explanation
        5. Methodology — how the project works
        6. Technologies — tools and frameworks
        7. Application Area — domain context
        8. Keywords — explicit topic markers
        """
        parts = []

        # Priority ordering: most semantically important fields first
        field_order = [
            ('title', 'Project: '),
            ('problem_statement', 'Problem: '),
            ('objectives', 'Objectives: '),
            ('description', 'Description: '),
            ('methodology', 'Methodology: '),
            ('technologies', 'Technologies: '),
            ('application_area', 'Domain: '),
            ('keywords', 'Keywords: '),
            ('dataset', 'Dataset: '),
            ('expected_outcome', 'Expected Outcome: '),
            ('abstract', ''),
        ]

        for field_name, prefix in field_order:
            value = project_data.get(field_name)
            if value and str(value).strip():
                cleaned = self.clean_text(str(value))
                if cleaned:
                    parts.append(f"{prefix}{cleaned}")

        canonical = ' . '.join(parts)

        return canonical

    # ────────────────────────────────────────────
    # Step 7: Full Processing Pipeline
    # ────────────────────────────────────────────
    def process_project_text(self, project_data: Dict) -> Dict:
        """
        Run the complete text processing pipeline on a project proposal.
        
        Returns a dictionary with:
        - cleaned_fields: individually cleaned project fields
        - canonical_representation: combined text for embedding
        - keywords: extracted keywords (RAKE)
        - technical_terms: identified technical terms
        - processing_summary: what was done
        """
        # Step 1: Clean each field individually
        cleaned_fields = {}
        raw_combined = ""

        text_fields = [
            'title', 'description', 'problem_statement', 'objectives',
            'methodology', 'technologies', 'dataset', 'expected_outcome',
            'application_area', 'keywords', 'abstract'
        ]

        field_lengths = {}
        for field in text_fields:
            raw_value = project_data.get(field, "")
            if raw_value and str(raw_value).strip():
                cleaned = self.clean_text(str(raw_value))
                cleaned_fields[field] = cleaned
                raw_combined += " " + cleaned
                field_lengths[field] = len(cleaned)

        # Step 2: Build canonical representation
        canonical = self.build_canonical_representation(project_data)

        # Step 3: Extract keywords from combined text
        keywords = self.extract_keywords(raw_combined)

        # Step 4: Extract technical terms
        technical_terms = self.extract_technical_terms(raw_combined)

        # Step 5: Get normalized version (for analysis, not for embedding)
        normalized_combined = self.normalize_text(raw_combined)

        return {
            'cleaned_fields': cleaned_fields,
            'canonical_representation': canonical,
            'normalized_text': normalized_combined,
            'keywords': keywords,
            'technical_terms': technical_terms,
            'processing_summary': {
                'fields_processed': list(cleaned_fields.keys()),
                'field_lengths': field_lengths,
                'total_keywords_extracted': len(keywords),
                'technical_terms_found': len(technical_terms),
                'canonical_length': len(canonical),
            }
        }


# Module-level singleton for convenience
text_processor = TextProcessor()
