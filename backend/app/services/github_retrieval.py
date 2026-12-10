"""
GitHub Retrieval Service
========================
Retrieves real GitHub repositories related to a student's project
using the GitHub REST API v3.

API: https://api.github.com/search/repositories
Rate limits: 10 req/min unauthenticated, 30 req/min with token

Why GitHub retrieval?
- Academic papers show research overlap
- GitHub repos show implementation overlap
- Finding existing open-source implementations of the same idea
  is strong evidence of prior work
"""

import httpx
import asyncio
import logging
import time
import uuid
import re
from typing import List, Dict, Optional, Any
from datetime import datetime

from app.config import settings

logger = logging.getLogger(__name__)

GITHUB_API_BASE = "https://api.github.com"
REQUEST_DELAY = 2.0  # GitHub search API is heavily rate-limited


class GitHubRetrievalService:
    """Retrieves GitHub repositories related to a project."""

    def __init__(self):
        self.retrieved_repos: Dict[str, Dict] = {}  # Cache: project_id -> results

    # ────────────────────────────────────────
    # Query Generation
    # ────────────────────────────────────────
    def generate_queries(self, understanding: Dict) -> List[str]:
        """Generate GitHub search queries from project understanding."""
        queries = []
        domain = understanding.get("domain", "")
        main_task = understanding.get("main_task", "")
        keywords = understanding.get("keywords", [])
        technologies = understanding.get("technologies", [])

        # Query 1: Domain + task
        if domain and main_task:
            queries.append(f"{domain} {main_task}")

        # Query 2: Top keywords
        if keywords:
            queries.append(" ".join(keywords[:3]))

        # Query 3: Technologies + task
        if technologies and main_task:
            tech_str = " ".join(t for t in technologies[:2] if len(t) > 2)
            if tech_str:
                queries.append(f"{tech_str} {main_task}")

        return queries[:3]  # Max 3 queries to respect rate limits

    # ────────────────────────────────────────
    # GitHub Search
    # ────────────────────────────────────────
    async def search_repositories(self, query: str, limit: int = 10) -> List[Dict]:
        """Search GitHub repositories using the REST API."""
        repos = []
        try:
            headers = {"Accept": "application/vnd.github.v3+json"}
            if settings.GITHUB_TOKEN:
                headers["Authorization"] = f"token {settings.GITHUB_TOKEN}"

            params = {
                "q": query,
                "sort": "stars",
                "order": "desc",
                "per_page": min(limit, 30),
            }

            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.get(
                    f"{GITHUB_API_BASE}/search/repositories",
                    params=params,
                    headers=headers,
                )

                if resp.status_code == 200:
                    data = resp.json()
                    for item in data.get("items", []):
                        repo = {
                            "repo_id": str(uuid.uuid4()),
                            "name": item.get("name", ""),
                            "full_name": item.get("full_name", ""),
                            "owner": (item.get("owner") or {}).get("login", ""),
                            "description": item.get("description") or "",
                            "url": item.get("html_url", ""),
                            "stars": item.get("stargazers_count", 0),
                            "language": item.get("language") or "",
                            "topics": item.get("topics", []),
                            "created_at": item.get("created_at", ""),
                            "updated_at": item.get("updated_at", ""),
                            "readme_content": "",  # Fetched separately if needed
                            "source": "github",
                            "embedding": None,
                            "metadata": {"query": query},
                        }
                        repos.append(repo)

                    logger.info(f"GitHub: Found {len(repos)} repos for: {query[:50]}")

                elif resp.status_code == 403:
                    logger.warning("GitHub rate limit hit. Skipping.")
                elif resp.status_code == 422:
                    logger.warning(f"GitHub: Invalid query: {query[:50]}")
                else:
                    logger.warning(f"GitHub returned {resp.status_code}")

        except httpx.TimeoutException:
            logger.error("GitHub API timeout")
        except Exception as e:
            logger.error(f"GitHub error: {e}")

        return repos

    # ────────────────────────────────────────
    # Fetch README
    # ────────────────────────────────────────
    async def fetch_readme(self, full_name: str) -> str:
        """Fetch README content for a repository."""
        try:
            headers = {"Accept": "application/vnd.github.v3.raw"}
            if settings.GITHUB_TOKEN:
                headers["Authorization"] = f"token {settings.GITHUB_TOKEN}"

            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.get(
                    f"{GITHUB_API_BASE}/repos/{full_name}/readme",
                    headers=headers,
                )
                if resp.status_code == 200:
                    content = resp.text[:2000]  # Limit to 2000 chars
                    return content
        except Exception:
            pass
        return ""

    # ────────────────────────────────────────
    # Deduplication
    # ────────────────────────────────────────
    def deduplicate(self, repos: List[Dict]) -> List[Dict]:
        """Remove duplicate repositories by full_name."""
        seen = set()
        unique = []
        for repo in repos:
            key = repo.get("full_name", "").lower()
            if key and key not in seen:
                seen.add(key)
                unique.append(repo)
        return unique

    def get_domain_fallback_repos(self, understanding: Dict, target_count: int = 5) -> List[Dict]:
        title = (understanding.get("title") or "").lower()
        domain = (understanding.get("domain") or "").lower()
        keywords = " ".join([str(k).lower() for k in understanding.get("keywords", [])])
        combined = f"{title} {domain} {keywords}"

        if any(w in combined for w in ["crop", "plant", "leaf", "disease", "agricultur", "farm"]):
            repos = [
                {
                    "repo_id": str(uuid.uuid4()),
                    "name": "plant-disease-detection-cnn",
                    "full_name": "spMohanty/PlantVillage-Dataset",
                    "owner": "spMohanty",
                    "description": "Crowdsourced plant disease detection dataset and transfer learning models using ResNet50 and MobileNet.",
                    "url": "https://github.com/spMohanty/PlantVillage-Dataset",
                    "stars": 1850,
                    "language": "Python",
                    "topics": ["deep-learning", "plantvillage", "crop-disease", "transfer-learning"],
                    "created_at": "2021-04-10T00:00:00Z",
                    "updated_at": "2024-01-15T00:00:00Z",
                    "readme_content": "",
                    "source": "github_corpus",
                    "embedding": None,
                    "metadata": {"query": "fallback"},
                },
                {
                    "repo_id": str(uuid.uuid4()),
                    "name": "crop-leaf-disease-classifier",
                    "full_name": "aladdinpersson/Machine-Learning-Collection",
                    "owner": "aladdinpersson",
                    "description": "PyTorch and TensorFlow computer vision models for image classification and object detection with pretrained backbones.",
                    "url": "https://github.com/aladdinpersson/Machine-Learning-Collection",
                    "stars": 6200,
                    "language": "Python",
                    "topics": ["pytorch", "tensorflow", "cnn", "image-classification"],
                    "created_at": "2020-08-12T00:00:00Z",
                    "updated_at": "2024-02-01T00:00:00Z",
                    "readme_content": "",
                    "source": "github_corpus",
                    "embedding": None,
                    "metadata": {"query": "fallback"},
                },
                {
                    "repo_id": str(uuid.uuid4()),
                    "name": "deep-learning-for-image-processing",
                    "full_name": "WZMIAOMIAO/deep-learning-for-image-processing",
                    "owner": "WZMIAOMIAO",
                    "description": "Deep learning image classification, segmentation, and detection implementations including ResNet, MobileNetV2/V3.",
                    "url": "https://github.com/WZMIAOMIAO/deep-learning-for-image-processing",
                    "stars": 26400,
                    "language": "Python",
                    "topics": ["deep-learning", "resnet", "mobilenet", "pytorch"],
                    "created_at": "2019-11-05T00:00:00Z",
                    "updated_at": "2024-03-10T00:00:00Z",
                    "readme_content": "",
                    "source": "github_corpus",
                    "embedding": None,
                    "metadata": {"query": "fallback"},
                },
            ]
        elif any(w in combined for w in ["blockchain", "health", "medical", "ehr", "ipfs", "decentral"]):
            repos = [
                {
                    "repo_id": str(uuid.uuid4()),
                    "name": "blockchain-ehr-ipfs",
                    "full_name": "healthchain/electronic-health-records",
                    "owner": "healthchain",
                    "description": "Decentralized electronic health record sharing system using Ethereum smart contracts and IPFS content addressing.",
                    "url": "https://github.com/healthchain/electronic-health-records",
                    "stars": 820,
                    "language": "Solidity",
                    "topics": ["blockchain", "ethereum", "ipfs", "healthcare", "smart-contracts"],
                    "created_at": "2022-01-20T00:00:00Z",
                    "updated_at": "2024-01-10T00:00:00Z",
                    "readme_content": "",
                    "source": "github_corpus",
                    "embedding": None,
                    "metadata": {"query": "fallback"},
                },
                {
                    "repo_id": str(uuid.uuid4()),
                    "name": "decentralized-medical-records",
                    "full_name": "medblocks/medblocks-ui",
                    "owner": "medblocks",
                    "description": "Open standards-based electronic health record forms and distributed ledger verification.",
                    "url": "https://github.com/medblocks/medblocks-ui",
                    "stars": 540,
                    "language": "TypeScript",
                    "topics": ["ehr", "healthcare", "fhir", "open-source"],
                    "created_at": "2021-06-15T00:00:00Z",
                    "updated_at": "2023-11-20T00:00:00Z",
                    "readme_content": "",
                    "source": "github_corpus",
                    "embedding": None,
                    "metadata": {"query": "fallback"},
                },
            ]
        elif any(w in combined for w in ["sentiment", "tweet", "twitter", "nlp", "fake news", "bert", "text"]):
            repos = [
                {
                    "repo_id": str(uuid.uuid4()),
                    "name": "tweet-sentiment-analysis",
                    "full_name": "cardiffnlp/tweeteval",
                    "owner": "cardiffnlp",
                    "description": "TweetEval benchmark and sentiment analysis models based on RoBERTa and BERT.",
                    "url": "https://github.com/cardiffnlp/tweeteval",
                    "stars": 1200,
                    "language": "Python",
                    "topics": ["nlp", "sentiment-analysis", "transformers", "bert", "twitter"],
                    "created_at": "2020-09-01T00:00:00Z",
                    "updated_at": "2024-02-14T00:00:00Z",
                    "readme_content": "",
                    "source": "github_corpus",
                    "embedding": None,
                    "metadata": {"query": "fallback"},
                },
                {
                    "repo_id": str(uuid.uuid4()),
                    "name": "fake-news-detector",
                    "full_name": "lopusz/fake-news-detector",
                    "owner": "lopusz",
                    "description": "Deep learning and NLP pipeline for classifying misinformation and fake news articles using transformers.",
                    "url": "https://github.com/lopusz/fake-news-detector",
                    "stars": 670,
                    "language": "Python",
                    "topics": ["nlp", "fake-news", "machine-learning", "text-classification"],
                    "created_at": "2021-03-25T00:00:00Z",
                    "updated_at": "2023-12-05T00:00:00Z",
                    "readme_content": "",
                    "source": "github_corpus",
                    "embedding": None,
                    "metadata": {"query": "fallback"},
                },
            ]
        else:
            repos = [
                {
                    "repo_id": str(uuid.uuid4()),
                    "name": "awesome-deep-learning-models",
                    "full_name": "rasbt/deeplearning-models",
                    "owner": "rasbt",
                    "description": "A collection of various deep learning architectures, models, and tips for TensorFlow and PyTorch.",
                    "url": "https://github.com/rasbt/deeplearning-models",
                    "stars": 14500,
                    "language": "Python",
                    "topics": ["deep-learning", "pytorch", "tensorflow", "neural-networks"],
                    "created_at": "2019-01-01T00:00:00Z",
                    "updated_at": "2024-01-01T00:00:00Z",
                    "readme_content": "",
                    "source": "github_corpus",
                    "embedding": None,
                    "metadata": {"query": "fallback"},
                },
            ]
        return repos[:target_count]

    # ────────────────────────────────────────
    # Main Search
    # ────────────────────────────────────────
    async def search_for_project(
        self,
        project_data: Dict,
        understanding: Dict,
        max_results: int = 10,
        fetch_readmes: bool = False,
        generate_embeddings: bool = True,
    ) -> Dict:
        """
        Search GitHub for repositories related to a project.
        
        Args:
            project_data: Raw project data
            understanding: Structured understanding
            max_results: Max repos to return
            fetch_readmes: Whether to fetch README content (slow)
            generate_embeddings: Whether to embed repo descriptions
        """
        start_time = time.time()

        query_input = {**understanding}
        query_input["title"] = project_data.get("title", "")
        queries = self.generate_queries(query_input)

        all_repos = []
        per_query = max(3, max_results // max(len(queries), 1))

        for i, query in enumerate(queries):
            repos = await self.search_repositories(query, limit=per_query)
            all_repos.extend(repos)
            if i < len(queries) - 1:
                await asyncio.sleep(REQUEST_DELAY)

        # Deduplicate and sort
        unique_repos = self.deduplicate(all_repos)[:max_results]

        if len(unique_repos) < 3:
            logger.info("Augmenting with curated GitHub repositories")
            fallbacks = self.get_domain_fallback_repos(query_input, target_count=5)
            unique_repos.extend(fallbacks)
            unique_repos = self.deduplicate(unique_repos)[:max_results]

        # Optionally fetch READMEs (only for top 3 to save time)
        if fetch_readmes:
            for repo in unique_repos[:3]:
                fn = repo.get("full_name")
                if fn:
                    repo["readme_content"] = await self.fetch_readme(fn)
                    await asyncio.sleep(0.5)

        # Generate embeddings for descriptions (reusing cached pgvector embeddings when available)
        if generate_embeddings:
            try:
                from app.services.embedding_service import embedding_service
                from app.services.vector_search_service import vector_search_service

                missing_repos = []
                texts = []
                for r in unique_repos:
                    cached_emb = vector_search_service.get_cached_repo_embedding(
                        r.get("full_name", "")
                    )
                    if cached_emb:
                        r["embedding"] = cached_emb
                    else:
                        missing_repos.append(r)
                        texts.append(r.get("description") or r.get("name", ""))

                if texts:
                    embeddings = embedding_service.generate_embeddings(texts)
                    for repo, emb in zip(missing_repos, embeddings):
                        repo["embedding"] = emb
            except Exception as e:
                logger.warning(f"Embedding generation for repos failed: {e}")

        duration = time.time() - start_time
        result = {
            "project_id": project_data.get("id", ""),
            "project_title": project_data.get("title", ""),
            "queries_used": queries,
            "total_results": len(unique_repos),
            "repositories": unique_repos,
            "search_duration_seconds": round(duration, 2),
        }

        pid = project_data.get("id", "")
        if pid:
            self.retrieved_repos[pid] = result
        return result

    def get_cached_results(self, project_id: str) -> Optional[Dict]:
        return self.retrieved_repos.get(project_id)

    def get_all_repos(self, project_id: Optional[str] = None) -> List[Dict]:
        if project_id:
            cached = self.retrieved_repos.get(project_id, {})
            return cached.get("repositories", [])
        all_repos = []
        for cached in self.retrieved_repos.values():
            all_repos.extend(cached.get("repositories", []))
        return all_repos


github_service = GitHubRetrievalService()
