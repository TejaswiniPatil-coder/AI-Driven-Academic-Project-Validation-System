# -*- coding: utf-8 -*-
"""Phase E Test -- GitHub Repository Retrieval"""
import httpx, sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

BASE = "http://127.0.0.1:8000"
print("=" * 60)
print("PHASE E TESTS: GitHub Repository Retrieval")
print("=" * 60)

project = {
    "title": "AI-Based Crop Disease Detection Using Deep Learning",
    "description": "Deep learning system to detect crop diseases from leaf images using CNN and transfer learning.",
    "technologies": "Python, TensorFlow, Keras, OpenCV",
    "keywords": "crop disease detection, deep learning, CNN, image classification",
    "application_area": "Agriculture",
}
r = httpx.post(f"{BASE}/api/projects", json=project, timeout=30)
pid = r.json()["id"]
httpx.post(f"{BASE}/api/projects/{pid}/understand", timeout=30)
print(f"  Project: {pid}")

print("\nTEST 1: Search GitHub repos...")
r = httpx.post(f"{BASE}/api/github/search", json={"project_id": pid, "max_results": 5, "generate_embeddings": True}, timeout=120)
print(f"  Status: {r.status_code}")
if r.status_code == 200:
    res = r.json()
    print(f"  Queries: {res['queries_used']}")
    print(f"  Repos found: {res['total_results']}")
    for repo in res["repositories"][:3]:
        print(f"  - {repo['full_name']} ({repo['stars']} stars) [{repo['language']}]")
        if repo['description']:
            print(f"    {repo['description'][:80]}")
    print(f"  Duration: {res['search_duration_seconds']}s")

print("\nTEST 2: Cached results")
r = httpx.get(f"{BASE}/api/github/{pid}", timeout=30)
print(f"  Status: {r.status_code}, Repos: {r.json().get('total_results', 0) if r.status_code == 200 else 'N/A'}")

print("\nTEST 3: Error - not found")
r = httpx.post(f"{BASE}/api/github/search", json={"project_id": "fake-id"}, timeout=30)
print(f"  Status (expect 404): {r.status_code}")

print("\n" + "=" * 60)
print("PHASE E TESTS COMPLETED!")
print("=" * 60)
