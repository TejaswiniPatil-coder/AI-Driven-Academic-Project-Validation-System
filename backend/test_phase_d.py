# -*- coding: utf-8 -*-
"""Phase D Test -- Academic Research Retrieval (Windows-safe)"""
import httpx
import json
import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

BASE = "http://127.0.0.1:8000"
print("=" * 60)
print("PHASE D TESTS: Academic Research Retrieval")
print("=" * 60)

project = {
    "title": "AI-Based Crop Disease Detection Using Deep Learning and Transfer Learning",
    "description": "This project develops a deep learning system to detect crop diseases from leaf images using CNN and transfer learning with ResNet50.",
    "problem_statement": "Crop diseases cause agricultural losses. Automated AI detection from leaf images can help farmers.",
    "objectives": "Build CNN classifier for crop diseases. Achieve 95% accuracy. Deploy as mobile app.",
    "methodology": "Transfer learning with ResNet50 on PlantVillage dataset. Data augmentation. Performance evaluation.",
    "technologies": "Python, TensorFlow, Keras, OpenCV, Flask",
    "keywords": "crop disease detection, deep learning, CNN, transfer learning, image classification",
    "application_area": "Agriculture, Smart Farming",
}

r = httpx.post(f"{BASE}/api/projects", json=project, timeout=30)
pid = r.json()["id"]
r = httpx.post(f"{BASE}/api/projects/{pid}/understand", timeout=30)
print(f"  Project: {pid}, Domain: {r.json()['concepts']['domain']}")

print("\nTEST 1: Search (Semantic Scholar + OpenAlex)...")
r = httpx.post(f"{BASE}/api/research/search", json={"project_id": pid, "max_results_per_source": 5, "generate_embeddings": True}, timeout=180)
print(f"  Status: {r.status_code}")
if r.status_code == 200:
    res = r.json()
    print(f"  Queries: {len(res['queries_used'])}, Results: {res['total_results']}, Sources: {res['sources']}")
    for d in res["documents"][:3]:
        title = d["title"][:70] if d.get("title") else "N/A"
        print(f"  - [{d['source']}] {title} ({d.get('year', '?')})")
    print(f"  Duration: {res['search_duration_seconds']}s")

print("\nTEST 2: Cached results")
r = httpx.get(f"{BASE}/api/research/{pid}", timeout=30)
print(f"  Status: {r.status_code}, Papers: {r.json().get('total_results', 0) if r.status_code == 200 else 'N/A'}")

print("\nTEST 3: Error - not understood")
r2 = httpx.post(f"{BASE}/api/projects", json={"title": "Test Proj Title", "description": "A test project not yet understood."}, timeout=30)
r = httpx.post(f"{BASE}/api/research/search", json={"project_id": r2.json()["id"]}, timeout=30)
print(f"  Status (expect 400): {r.status_code}")

print("\nTEST 4: Error - not found")
r = httpx.post(f"{BASE}/api/research/search", json={"project_id": "fake-id"}, timeout=30)
print(f"  Status (expect 404): {r.status_code}")

print("\n" + "=" * 60)
print("PHASE D TESTS COMPLETED!")
print("=" * 60)
