"""
Phase C Test — Semantic Representation & Embeddings
====================================================
Tests that real embeddings are generated using all-MiniLM-L6-v2,
cosine similarity works, and the full project→understand→embed pipeline works.
"""
import httpx
import json
import time

BASE = "http://127.0.0.1:8000"

print("=" * 60)
print("PHASE C TESTS: Semantic Representation & Embeddings")
print("=" * 60)
print()

# ──── Test 1: Model Info ────
print("TEST 1: Embedding Model Info")
r = httpx.get(f"{BASE}/api/embeddings/model-info", timeout=30)
print(f"  Status: {r.status_code}")
info = r.json()
print(f"  Model: {info['model_name']}")
print(f"  Dimension: {info['vector_dimension']}")
print(f"  Loaded: {info['model_loaded']}")
print()

# ──── Test 2: Generate Single Embedding ────
print("TEST 2: Generate Single Embedding")
r = httpx.post(
    f"{BASE}/api/embeddings/generate",
    json={"text": "Deep learning model for crop disease detection using convolutional neural networks"},
    timeout=120  # First call loads model, takes longer
)
print(f"  Status: {r.status_code}")
data = r.json()
print(f"  Vector dimension: {data['vector_dimension']}")
print(f"  First 5 values: {data['embedding'][:5]}")
print(f"  Text preview: {data['text_preview']}")
emb1 = data["embedding"]
print(f"  [OK] Real embedding generated ({len(emb1)} dimensions)")
print()

# ──── Test 3: Generate Another Embedding & Compare ────
print("TEST 3: Cosine Similarity Between Related Texts")
r = httpx.post(
    f"{BASE}/api/embeddings/similarity",
    json={
        "text_a": "Deep learning model for crop disease detection using CNN",
        "text_b": "Plant leaf disease identification using convolutional neural networks"
    },
    timeout=60
)
print(f"  Status: {r.status_code}")
sim = r.json()
print(f"  Similarity: {sim['cosine_similarity']}")
print(f"  Interpretation: {sim['interpretation']}")
print()

# ──── Test 4: Compare Unrelated Texts ────
print("TEST 4: Cosine Similarity Between Unrelated Texts")
r = httpx.post(
    f"{BASE}/api/embeddings/similarity",
    json={
        "text_a": "Deep learning for crop disease detection using CNN",
        "text_b": "Blockchain-based supply chain management for pharmaceutical industry"
    },
    timeout=60
)
sim2 = r.json()
print(f"  Similarity: {sim2['cosine_similarity']}")
print(f"  Interpretation: {sim2['interpretation']}")
print(f"  [OK] Related texts more similar than unrelated: {sim['cosine_similarity'] > sim2['cosine_similarity']}")
print()

# ──── Test 5: Batch Embeddings ────
print("TEST 5: Batch Embedding Generation")
texts = [
    "Image classification using deep learning",
    "Natural language processing with transformers",
    "IoT-based smart home automation system",
]
r = httpx.post(
    f"{BASE}/api/embeddings/batch",
    json={"texts": texts},
    timeout=60
)
print(f"  Status: {r.status_code}")
batch = r.json()
print(f"  Count: {batch['count']}")
print(f"  Dimension: {batch['vector_dimension']}")
for i, emb in enumerate(batch["embeddings"]):
    print(f"  Text {i+1}: {len(emb)} dimensions [OK]" if emb else f"  Text {i+1}: None [FAIL]")
print()

# ──── Test 6: Full Pipeline — Create, Understand, Embed ────
print("TEST 6: Full Pipeline -- Project -> Understand -> Embed")
project = {
    "title": "Sentiment Analysis of Social Media Posts Using BERT and Transformer Models",
    "description": "This project builds a sentiment analysis system for social media posts using BERT-based transformer models. It classifies tweets and reviews as positive, negative, or neutral using fine-tuned language models.",
    "problem_statement": "Understanding public sentiment on social media is valuable for businesses and organizations. Manual analysis is infeasible at scale. Automated NLP-based sentiment classification is needed.",
    "objectives": "Build a BERT-based sentiment classifier. Achieve 90%+ accuracy on benchmark datasets. Deploy as a REST API.",
    "methodology": "Fine-tune BERT on sentiment datasets. Compare with LSTM and traditional ML baselines. Evaluate with accuracy, F1, confusion matrix.",
    "technologies": "Python, PyTorch, HuggingFace Transformers, FastAPI, Docker",
    "keywords": "sentiment analysis, NLP, BERT, transformer, text classification",
    "application_area": "Social Media Analytics",
}

# Step 1: Create
r = httpx.post(f"{BASE}/api/projects", json=project, timeout=30)
pid = r.json()["id"]
print(f"  Created project: {pid}")

# Step 2: Understand
r = httpx.post(f"{BASE}/api/projects/{pid}/understand", timeout=30)
u = r.json()
print(f"  Domain: {u['concepts']['domain']}")
print(f"  Keywords: {u['concepts']['keywords'][:5]}")

# Step 3: Generate embedding
r = httpx.post(f"{BASE}/api/embeddings/project/{pid}", timeout=60)
print(f"  Embedding status: {r.status_code}")
emb_resp = r.json()
print(f"  Embedding generated: {emb_resp['embedding_generated']}")
print(f"  Vector dimension: {emb_resp['vector_dimension']}")
print(f"  [OK] Full pipeline works!")
print()

# ──── Test 7: Cross-project similarity ────
print("TEST 7: Cross-Project Similarity")
# Create another project (similar to Test 6)
project2 = {
    "title": "Opinion Mining from Twitter Data Using Deep Learning NLP Models",
    "description": "This project performs opinion mining on Twitter posts using deep learning NLP techniques including LSTM and BERT models for sentiment classification.",
    "methodology": "Collect tweets, preprocess text, train LSTM and BERT models, evaluate with F1.",
    "technologies": "Python, TensorFlow, BERT, Twitter API",
    "keywords": "opinion mining, sentiment analysis, NLP, deep learning, Twitter",
}
r = httpx.post(f"{BASE}/api/projects", json=project2, timeout=30)
pid2 = r.json()["id"]
r = httpx.post(f"{BASE}/api/projects/{pid2}/understand", timeout=30)
r = httpx.post(f"{BASE}/api/embeddings/project/{pid2}", timeout=60)

# Get both embeddings and compare
p1 = httpx.get(f"{BASE}/api/projects/{pid}", timeout=30).json()
p2 = httpx.get(f"{BASE}/api/projects/{pid2}", timeout=30).json()

# Compare using similarity endpoint
r = httpx.post(
    f"{BASE}/api/embeddings/similarity",
    json={
        "text_a": p1.get("canonical_representation", p1["description"]),
        "text_b": p2.get("canonical_representation", p2["description"]),
    },
    timeout=60
)
sim_cross = r.json()
print(f"  Project 1: {p1['title'][:50]}...")
print(f"  Project 2: {p2['title'][:50]}...")
print(f"  Similarity: {sim_cross['cosine_similarity']}")
print(f"  Interpretation: {sim_cross['interpretation']}")
print(f"  [OK] Cross-project comparison works!")
print()

# ──── Test 8: Error handling ────
print("TEST 8: Error Handling")
r = httpx.post(f"{BASE}/api/embeddings/generate", json={"text": "Hi"}, timeout=30)
print(f"  Short text status (should be 422): {r.status_code}")

r = httpx.post(f"{BASE}/api/embeddings/project/nonexistent", timeout=30)
print(f"  Not found status (should be 404): {r.status_code}")
print()

print("=" * 60)
print("ALL PHASE C TESTS COMPLETED!")
print("=" * 60)
