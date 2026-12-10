"""
Project Understanding Service
=============================
Analyzes a student's project proposal and creates a structured representation.

This is the "brain" of project understanding — it takes raw project input and
extracts meaningful structured information:
- Domain (what academic field does this belong to?)
- Problem (what problem is being solved?)
- Main task (what is the primary technical task?)
- Objectives (what are the goals?)
- Methodology components
- Technologies and tools
- Key concepts

Why do we need this?
- Raw student input is unstructured text
- We need structured concepts for overlap analysis later
- Domain identification helps focus research retrieval
- Concept extraction enables feature-level comparison

Viva Explanation:
- Project understanding converts a free-form project proposal into a structured
  "knowledge card" that the system can reason about.
- Think of it like a librarian reading a book proposal and categorizing it:
  "This is a Computer Vision project about disease detection using CNNs."
"""

from typing import Dict, List, Optional, Any
from app.services.text_processing import TextProcessor, text_processor


# ════════════════════════════════════════════════
# Domain Taxonomy
# ════════════════════════════════════════════════
# Maps keywords/phrases to academic domains.
# When we find these terms in a project, we can identify its domain.

DOMAIN_TAXONOMY = {
    "Machine Learning": [
        "machine learning", "ml", "supervised learning", "unsupervised learning",
        "classification", "regression", "clustering", "random forest",
        "decision tree", "svm", "support vector", "gradient boosting",
        "xgboost", "ensemble", "feature engineering", "model training",
        "cross-validation", "hyperparameter", "scikit-learn", "sklearn"
    ],
    "Deep Learning": [
        "deep learning", "dl", "neural network", "cnn", "rnn", "lstm",
        "gru", "transformer", "attention mechanism", "resnet", "vgg",
        "inception", "mobilenet", "densenet", "autoencoder", "vae", "gan",
        "generative adversarial", "diffusion model", "pytorch", "tensorflow",
        "keras", "fine-tuning", "transfer learning", "dropout", "batch normalization"
    ],
    "Natural Language Processing": [
        "nlp", "natural language", "text mining", "text classification",
        "sentiment analysis", "named entity", "ner", "pos tagging",
        "language model", "word embedding", "word2vec", "glove",
        "bert", "gpt", "llm", "large language model", "chatbot",
        "text generation", "summarization", "translation", "tokenization",
        "speech recognition", "text-to-speech", "rag", "langchain",
        "huggingface", "question answering", "information extraction"
    ],
    "Computer Vision": [
        "computer vision", "image processing", "image classification",
        "object detection", "image segmentation", "face recognition",
        "face detection", "pose estimation", "gesture recognition",
        "optical character recognition", "ocr", "yolo", "ssd", "rcnn",
        "faster rcnn", "mask rcnn", "unet", "opencv", "image generation",
        "super resolution", "style transfer", "video analysis", "mediapipe",
        "lidar", "depth estimation", "3d reconstruction"
    ],
    "Data Science & Analytics": [
        "data science", "data analytics", "data analysis", "data visualization",
        "exploratory data analysis", "eda", "statistical analysis",
        "data mining", "big data", "data pipeline", "etl",
        "pandas", "numpy", "matplotlib", "seaborn", "plotly",
        "tableau", "power bi", "dashboard", "reporting", "insight"
    ],
    "Web Development": [
        "web development", "web application", "website", "frontend",
        "backend", "full stack", "react", "angular", "vue", "svelte",
        "node", "express", "django", "flask", "fastapi", "spring",
        "rest api", "graphql", "html", "css", "javascript", "typescript",
        "responsive design", "single page application", "spa", "pwa"
    ],
    "Internet of Things": [
        "iot", "internet of things", "smart home", "smart city",
        "sensor", "actuator", "raspberry pi", "arduino", "esp32",
        "mqtt", "zigbee", "lorawan", "edge computing", "fog computing",
        "embedded system", "microcontroller", "wearable", "gpio",
        "smart agriculture", "smart health"
    ],
    "Cybersecurity": [
        "cybersecurity", "security", "encryption", "cryptography",
        "intrusion detection", "ids", "ips", "firewall", "malware",
        "phishing", "vulnerability", "penetration testing", "ethical hacking",
        "authentication", "authorization", "access control", "threat",
        "anomaly detection", "network security", "ssl", "tls",
        "blockchain security", "digital forensics"
    ],
    "Blockchain": [
        "blockchain", "cryptocurrency", "smart contract", "ethereum",
        "solidity", "decentralized", "dapp", "defi", "nft",
        "consensus", "mining", "distributed ledger", "web3",
        "token", "wallet", "hyperledger"
    ],
    "Cloud Computing": [
        "cloud computing", "cloud", "aws", "azure", "gcp",
        "google cloud", "serverless", "lambda", "docker", "kubernetes",
        "microservice", "containerization", "devops", "ci/cd",
        "iaas", "paas", "saas", "cloud native", "orchestration"
    ],
    "Mobile Development": [
        "mobile app", "android", "ios", "flutter", "react native",
        "kotlin", "swift", "mobile development", "xamarin",
        "cross-platform", "progressive web app", "mobile ui"
    ],
    "Healthcare & Bioinformatics": [
        "healthcare", "medical", "health", "clinical", "diagnosis",
        "disease detection", "disease prediction", "patient",
        "electronic health record", "ehr", "medical imaging",
        "drug discovery", "genomics", "bioinformatics", "radiology",
        "pathology", "telemedicine", "mental health", "epidemic",
        "covid", "pandemic"
    ],
    "Robotics & Autonomous Systems": [
        "robotics", "robot", "autonomous", "self-driving",
        "autonomous vehicle", "drone", "uav", "navigation",
        "slam", "path planning", "reinforcement learning",
        "control system", "actuator", "ros"
    ],
    "Recommendation Systems": [
        "recommendation system", "recommender", "collaborative filtering",
        "content-based filtering", "hybrid recommendation", "user preference",
        "personalization", "matrix factorization"
    ],
    "Database & Information Retrieval": [
        "database", "information retrieval", "search engine",
        "indexing", "query optimization", "nosql", "mongodb",
        "postgresql", "mysql", "redis", "elasticsearch",
        "knowledge graph", "ontology", "semantic search"
    ],
}


class ProjectUnderstanding:
    """
    Analyzes a project proposal and creates a structured understanding.
    
    Pipeline:
    1. Run text processing on all fields
    2. Identify the project domain from content
    3. Extract the core problem
    4. Identify the main technical task
    5. Parse objectives into a list
    6. Identify methodology components
    7. Extract technologies
    8. Compile key concepts
    9. Build canonical representation
    
    Usage:
        understanding = ProjectUnderstanding()
        result = understanding.analyze(project_data)
    """

    def __init__(self, processor: Optional[TextProcessor] = None):
        self.processor = processor or text_processor

    # ──────────────────────────────────────────────
    # Domain Identification
    # ──────────────────────────────────────────────
    def identify_domain(self, text: str) -> str:
        """
        Identify the academic/technical domain of the project.
        
        How it works:
        1. Convert text to lowercase
        2. For each domain in our taxonomy, count how many of its
           keywords appear in the text
        3. The domain with the most keyword matches wins
        4. If no matches, return 'General Computer Science'
        
        Why keyword matching?
        - Simple, explainable, deterministic
        - No ML model needed for domain classification
        - Works well for academic project categorization
        - Easy to extend by adding new domains/keywords
        """
        if not text:
            return "General Computer Science"

        text_lower = text.lower()
        domain_scores: Dict[str, int] = {}

        for domain, keywords in DOMAIN_TAXONOMY.items():
            score = 0
            for keyword in keywords:
                if keyword in text_lower:
                    # Multi-word matches get higher weight
                    weight = len(keyword.split())
                    score += weight
            if score > 0:
                domain_scores[domain] = score

        if not domain_scores:
            return "General Computer Science"

        # Return the domain with highest score
        best_domain = max(domain_scores, key=domain_scores.get)
        return best_domain

    # ──────────────────────────────────────────────
    # Problem Extraction
    # ──────────────────────────────────────────────
    def extract_problem(self, project_data: Dict) -> str:
        """
        Extract the core problem being addressed.
        
        Priority:
        1. Use explicit problem_statement if provided
        2. Else use first 2 sentences of description
        3. Else use the title
        """
        problem = project_data.get('problem_statement', '')
        if problem and problem.strip():
            cleaned = self.processor.clean_text(problem)
            # Take first 2 sentences if very long
            sentences = self.processor.split_sentences(cleaned)
            return ' '.join(sentences[:2])

        description = project_data.get('description', '')
        if description and description.strip():
            cleaned = self.processor.clean_text(description)
            sentences = self.processor.split_sentences(cleaned)
            return ' '.join(sentences[:2])

        return project_data.get('title', 'Not specified')

    # ──────────────────────────────────────────────
    # Main Task Identification
    # ──────────────────────────────────────────────
    def identify_main_task(self, project_data: Dict) -> str:
        """
        Identify the primary technical task of the project.
        
        Common tasks: classification, detection, prediction, generation,
        recommendation, analysis, retrieval, segmentation, etc.
        
        Strategy: Look for task-related keywords in title and description.
        """
        task_keywords = {
            'classification': ['classification', 'classify', 'categorize', 'categorization'],
            'detection': ['detection', 'detect', 'identifying', 'recognize', 'recognition'],
            'prediction': ['prediction', 'predict', 'forecast', 'forecasting'],
            'generation': ['generation', 'generate', 'synthesis', 'creating'],
            'recommendation': ['recommendation', 'recommend', 'suggest', 'personalize'],
            'segmentation': ['segmentation', 'segment', 'partition'],
            'analysis': ['analysis', 'analyze', 'analytics', 'assessment', 'evaluation'],
            'retrieval': ['retrieval', 'retrieve', 'search', 'query', 'finding'],
            'translation': ['translation', 'translate', 'converting'],
            'summarization': ['summarization', 'summarize', 'summary'],
            'optimization': ['optimization', 'optimize', 'scheduling', 'allocation'],
            'monitoring': ['monitoring', 'monitor', 'tracking', 'surveillance'],
            'automation': ['automation', 'automate', 'automated', 'autonomous'],
        }

        combined_text = ' '.join([
            str(project_data.get('title', '')),
            str(project_data.get('description', '')),
            str(project_data.get('problem_statement', '')),
        ]).lower()

        task_scores = {}
        for task, keywords in task_keywords.items():
            score = sum(1 for kw in keywords if kw in combined_text)
            if score > 0:
                task_scores[task] = score

        if task_scores:
            return max(task_scores, key=task_scores.get)

        return "analysis"  # Default task

    # ──────────────────────────────────────────────
    # Objectives Parsing
    # ──────────────────────────────────────────────
    def parse_objectives(self, objectives_text: Optional[str]) -> List[str]:
        """
        Parse objectives text into a list of individual objectives.
        
        Handles multiple formats:
        - Comma-separated
        - Newline-separated
        - Numbered lists (1. 2. 3.)
        - Bullet points
        """
        if not objectives_text or not objectives_text.strip():
            return []

        text = self.processor.clean_text(objectives_text)

        # Split by newlines first
        lines = [line.strip() for line in text.split('\n') if line.strip()]

        if len(lines) > 1:
            return [line for line in lines if len(line) > 5]

        # Try splitting by common separators
        # Check for semicolons
        if ';' in text:
            parts = [p.strip() for p in text.split(';') if p.strip()]
            if len(parts) > 1:
                return parts

        # Check for numbered items like "1. ... 2. ... 3. ..."
        import re
        numbered = re.split(r'\d+[\.\)]\s*', text)
        numbered = [p.strip() for p in numbered if p.strip() and len(p.strip()) > 5]
        if len(numbered) > 1:
            return numbered

        # Check for comma-separated items (only if items are reasonably short)
        if ',' in text:
            parts = [p.strip() for p in text.split(',') if p.strip()]
            if len(parts) > 1 and all(len(p) < 200 for p in parts):
                return parts

        # Return as single objective
        return [text] if text else []

    # ──────────────────────────────────────────────
    # Methodology Extraction
    # ──────────────────────────────────────────────
    def extract_methodology(self, project_data: Dict) -> List[str]:
        """
        Extract methodology components from the project.
        
        Looks at the methodology field and description for methodological keywords.
        """
        methodology_text = project_data.get('methodology', '')
        if methodology_text and methodology_text.strip():
            return self.parse_objectives(methodology_text)

        # Fall back to searching description for methodology hints
        description = project_data.get('description', '')
        if not description:
            return []

        method_terms = [
            'data collection', 'data preprocessing', 'feature extraction',
            'model training', 'model evaluation', 'testing', 'validation',
            'cross-validation', 'hyperparameter tuning', 'transfer learning',
            'fine-tuning', 'data augmentation', 'exploratory analysis',
            'literature review', 'prototype development', 'deployment',
            'api development', 'database design', 'user study',
            'comparative analysis', 'ablation study', 'benchmark'
        ]

        found = []
        desc_lower = description.lower()
        for term in method_terms:
            if term in desc_lower:
                found.append(term)

        return found if found else ['Not explicitly specified']

    # ──────────────────────────────────────────────
    # Technology Extraction
    # ──────────────────────────────────────────────
    def extract_technologies(self, project_data: Dict) -> List[str]:
        """
        Extract technologies, tools, and frameworks mentioned in the project.
        """
        techs = []

        # From explicit technologies field
        tech_text = project_data.get('technologies', '')
        if tech_text and tech_text.strip():
            # Split by commas, semicolons, or newlines
            import re
            parts = re.split(r'[,;\n]+', tech_text)
            techs.extend([p.strip() for p in parts if p.strip()])

        # Also extract from text processing
        combined = ' '.join([
            str(project_data.get(f, ''))
            for f in ['title', 'description', 'methodology', 'technologies']
            if project_data.get(f)
        ])

        technical_terms = self.processor.extract_technical_terms(combined)
        for term in technical_terms:
            if term not in [t.lower() for t in techs]:
                techs.append(term)

        return techs if techs else ['Not specified']

    # ──────────────────────────────────────────────
    # Key Concepts Compilation
    # ──────────────────────────────────────────────
    def compile_key_concepts(
        self,
        domain: str,
        keywords: List[str],
        technical_terms: List[str],
        main_task: str
    ) -> List[str]:
        """
        Compile a unified list of key concepts from various sources.
        These concepts will be used for overlap analysis later.
        """
        concepts = set()

        # Add domain
        concepts.add(domain.lower())

        # Add main task
        concepts.add(main_task.lower())

        # Add top keywords (first 10)
        for kw in keywords[:10]:
            concepts.add(kw.lower())

        # Add technical terms
        for term in technical_terms:
            concepts.add(term.lower())

        return sorted(list(concepts))

    # ══════════════════════════════════════════════
    # Main Analysis Method
    # ══════════════════════════════════════════════
    def analyze(self, project_data: Dict) -> Dict[str, Any]:
        """
        Run the complete project understanding pipeline.
        
        Input: Raw project data dictionary (from API request)
        Output: Structured understanding with all extracted information
        
        Pipeline:
        1. Text processing → clean, extract keywords
        2. Domain identification → categorize the project
        3. Problem extraction → identify core problem
        4. Task identification → what type of task is it
        5. Objectives parsing → list of goals
        6. Methodology extraction → approach components
        7. Technology extraction → tools and frameworks
        8. Concept compilation → unified concept list
        9. Canonical representation → text for embedding
        """
        # Step 1: Text processing
        processed = self.processor.process_project_text(project_data)

        # Step 2: Combine all text for domain analysis
        all_text = ' '.join([
            str(project_data.get(f, ''))
            for f in ['title', 'description', 'problem_statement', 'objectives',
                       'methodology', 'technologies', 'application_area',
                       'keywords', 'abstract']
            if project_data.get(f)
        ])

        # Step 3: Domain identification
        domain = self.identify_domain(all_text)

        # Check if application_area provides a more specific domain
        app_area = project_data.get('application_area', '')
        if app_area and app_area.strip():
            app_domain = self.identify_domain(app_area)
            if app_domain != "General Computer Science":
                domain = app_domain  # Prefer application-area domain if specific

        # Step 4: Problem extraction
        problem = self.extract_problem(project_data)

        # Step 5: Task identification
        main_task = self.identify_main_task(project_data)

        # Step 6: Objectives
        objectives = self.parse_objectives(project_data.get('objectives'))

        # Step 7: Methodology
        methodology = self.extract_methodology(project_data)

        # Step 8: Technologies
        technologies = self.extract_technologies(project_data)

        # Step 9: Key concepts
        key_concepts = self.compile_key_concepts(
            domain,
            processed['keywords'],
            processed['technical_terms'],
            main_task
        )

        # Step 10: Dataset info
        dataset = project_data.get('dataset', 'Not specified')
        if dataset:
            dataset = self.processor.clean_text(str(dataset))

        # Build the structured understanding
        understanding = {
            'domain': domain,
            'problem': problem,
            'main_task': main_task,
            'objectives': objectives,
            'methodology': methodology,
            'technologies': technologies,
            'dataset': dataset or 'Not specified',
            'application_area': project_data.get('application_area', 'Not specified'),
            'keywords': processed['keywords'],
            'technical_terms': processed['technical_terms'],
            'key_concepts': key_concepts,
            'canonical_representation': processed['canonical_representation'],
            'preprocessing_summary': processed['processing_summary'],
        }

        return understanding


# Module-level singleton
project_understanding = ProjectUnderstanding()
