# -*- coding: utf-8 -*-
"""
Full Pipeline Test -- Phases D through J
=========================================
Tests the complete analysis pipeline:
  Create -> Understand -> Search Papers -> Search GitHub -> 
  Similarity -> Overlap -> Originality -> Evidence
"""
import httpx, sys, json
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

BASE = "http://127.0.0.1:8000"
print("=" * 60)
print("FULL PIPELINE TEST (Phases D-J)")
print("=" * 60)

# Step 1: Create project
print("\n[1/3] Creating and understanding project...")
project = {
    "title": "AI-Based Crop Disease Detection Using Deep Learning and Transfer Learning",
    "description": "This project develops a deep learning system to detect crop diseases from leaf images using CNN and transfer learning with ResNet50 and MobileNet architectures.",
    "problem_statement": "Crop diseases cause massive agricultural losses worldwide. Manual disease identification is slow and requires expert knowledge.",
    "objectives": "Build CNN classifier for crop diseases. Achieve 95% accuracy. Deploy as mobile-friendly web app.",
    "methodology": "Transfer learning with ResNet50 on PlantVillage dataset. Data augmentation for class balance. Performance evaluation with accuracy, precision, recall, F1.",
    "technologies": "Python, TensorFlow, Keras, OpenCV, Flask, React Native",
    "keywords": "crop disease detection, deep learning, CNN, transfer learning, image classification, agriculture",
    "application_area": "Agriculture, Smart Farming",
}
r = httpx.post(f"{BASE}/api/projects", json=project, timeout=30)
assert r.status_code == 201
pid = r.json()["id"]
print(f"  Project ID: {pid}")

r = httpx.post(f"{BASE}/api/projects/{pid}/understand", timeout=30)
assert r.status_code == 200
u = r.json()["concepts"]
print(f"  Domain: {u['domain']}")
print(f"  Task: {u['main_task']}")
print(f"  Keywords: {len(u['keywords'])}")

# Step 2: Generate project embedding
print("\n[2/3] Generating project embedding...")
r = httpx.post(f"{BASE}/api/embeddings/project/{pid}", timeout=120)
print(f"  Embedding: {r.status_code} ({r.json().get('vector_dimension', '?')} dims)")

# Step 3: Run full analysis pipeline
print("\n[3/3] Running full analysis pipeline...")
print("  (Searching Semantic Scholar + OpenAlex + GitHub... ~30-120 seconds)")
r = httpx.post(
    f"{BASE}/api/analysis/full/{pid}",
    json={"max_academic_results": 5, "max_github_results": 5, "top_k": 10},
    timeout=300,
)
print(f"  Status: {r.status_code}")

if r.status_code == 200:
    result = r.json()
    print()
    print("=" * 60)
    print("ANALYSIS RESULTS")
    print("=" * 60)
    print(f"  Originality Score: {result['originality_score']}")
    print(f"  Overlap Score:     {result['overlap_score']}")
    print(f"  Indicator:         {result['indicator']}")
    print(f"  Interpretation:    {result['interpretation'][:120]}...")
    print()
    
    print("  Reasons:")
    for reason in result.get("reasons", []):
        print(f"    - {reason}")
    print()

    print("  Top Similar Papers:")
    for p in result.get("top_similar_papers", [])[:3]:
        print(f"    - {p['title'][:60]}... (sim={p['similarity_score']})")
    print()

    print("  Top Similar Repos:")
    for repo in result.get("top_similar_repos", [])[:3]:
        print(f"    - {repo['name']} ({repo['stars']} stars, sim={repo['similarity_score']})")
    print()

    print(f"  Similarity Stats: {result.get('similarity_stats', {})}")
    print(f"  Pipeline Duration: {result['pipeline_duration_seconds']}s")
    print()
    print(f"  Disclaimer: {result['disclaimer'][:100]}...")
    
    # Verify evidence endpoint
    print("\n  Checking evidence endpoint...")
    r2 = httpx.get(f"{BASE}/api/analysis/evidence/{pid}", timeout=30)
    print(f"  Evidence status: {r2.status_code}")
    if r2.status_code == 200:
        ev = r2.json()
        print(f"  Evidence keys: {list(ev.keys())}")
        print(f"  Academic papers in evidence: {ev['academic_evidence']['total_papers_retrieved']}")
        print(f"  GitHub repos in evidence: {ev['opensource_evidence']['total_repos_retrieved']}")
else:
    print(f"  ERROR: {r.text[:300]}")

# Error handling tests
print("\nERROR HANDLING:")
r = httpx.post(f"{BASE}/api/analysis/full/fake-id", timeout=30)
print(f"  Not found (expect 404): {r.status_code}")

r2 = httpx.post(f"{BASE}/api/projects", json={"title": "Quick Test", "description": "Not yet understood project for testing."}, timeout=30)
r = httpx.post(f"{BASE}/api/analysis/full/{r2.json()['id']}", timeout=30)
print(f"  Not understood (expect 400): {r.status_code}")

print("\n" + "=" * 60)
print("FULL PIPELINE TEST COMPLETED!")
print("=" * 60)
