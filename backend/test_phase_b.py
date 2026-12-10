"""Quick test script for Phase B — Project Input + Understanding pipeline."""
import httpx
import json

BASE = "http://127.0.0.1:8000"

# ──── Test 1: Health check ────
print("=" * 60)
print("TEST 1: Health Check")
r = httpx.get(f"{BASE}/")
print(f"Status: {r.status_code} -> {r.json()}")
print()

# ──── Test 2: Create a project ────
print("=" * 60)
print("TEST 2: Create Project")
project = {
    "title": "AI-Based Crop Disease Detection Using Deep Learning and Transfer Learning",
    "description": "This project develops a deep learning system to automatically detect and classify crop diseases from leaf images. Using transfer learning with pretrained CNN models like ResNet50 and MobileNet, the system will classify diseases across multiple crop types. The system will be deployed as a mobile application for farmers.",
    "problem_statement": "Crop diseases cause significant agricultural losses. Manual identification is slow, expensive, and requires expert knowledge. An automated AI-based system can help farmers quickly identify diseases and take preventive measures.",
    "objectives": "Develop a CNN-based image classification model for crop disease detection. Achieve at least 95% accuracy on standard datasets. Deploy as a mobile-friendly web application. Compare performance of different pretrained models.",
    "methodology": "Data collection from PlantVillage dataset. Data augmentation for class balance. Transfer learning with ResNet50, MobileNet, VGG16. Model training and hyperparameter tuning. Performance evaluation using accuracy, precision, recall, F1-score.",
    "technologies": "Python, TensorFlow, Keras, OpenCV, Flask, React Native, PostgreSQL",
    "dataset": "PlantVillage Dataset - 54,000 images of healthy and diseased plant leaves across 38 classes",
    "expected_outcome": "A mobile application that can identify crop diseases from leaf images with over 95% accuracy",
    "application_area": "Agriculture, Smart Farming, Precision Agriculture",
    "keywords": "crop disease detection, deep learning, CNN, transfer learning, image classification, agriculture, plant pathology",
    "abstract": "This project proposes an AI-driven crop disease detection system leveraging deep learning and transfer learning techniques."
}

r = httpx.post(f"{BASE}/api/projects", json=project, timeout=30)
print(f"Status: {r.status_code}")
data = r.json()
pid = data["id"]
print(f"Project ID: {pid}")
title = data["title"]
print(f"Title: {title}")
print()

# ──── Test 3: List projects ────
print("=" * 60)
print("TEST 3: List Projects")
r = httpx.get(f"{BASE}/api/projects")
print(f"Status: {r.status_code}")
listing = r.json()
print(f"Total projects: {listing['total']}")
print()

# ──── Test 4: Get project by ID ────
print("=" * 60)
print("TEST 4: Get Project by ID")
r = httpx.get(f"{BASE}/api/projects/{pid}")
print(f"Status: {r.status_code}")
print(f"Domain (before understanding): {r.json().get('domain')}")
print()

# ──── Test 5: Run understanding ────
print("=" * 60)
print("TEST 5: Run Project Understanding Pipeline")
r = httpx.post(f"{BASE}/api/projects/{pid}/understand", timeout=30)
print(f"Status: {r.status_code}")
u = r.json()
c = u["concepts"]
print(f"  Domain:           {c['domain']}")
print(f"  Problem:          {c['problem'][:100]}...")
print(f"  Main Task:        {c['main_task']}")
print(f"  Objectives:       {c['objectives']}")
print(f"  Methodology:      {c['methodology']}")
techs = c["technologies"]
print(f"  Technologies:     {techs}")
kws = c["keywords"]
print(f"  Keywords ({len(kws)}):    {kws[:8]}")
concepts = c["key_concepts"]
print(f"  Key Concepts ({len(concepts)}): {concepts[:10]}")
canon_len = len(c["canonical_representation"])
print(f"  Canonical repr:   {canon_len} chars")
print()
print("  Preprocessing Summary:")
print(json.dumps(u["preprocessing_summary"], indent=4))
print()

# ──── Test 6: Verify understanding is saved ────
print("=" * 60)
print("TEST 6: Verify Understanding Saved on Project")
r = httpx.get(f"{BASE}/api/projects/{pid}")
saved = r.json()
print(f"  Domain saved: {saved.get('domain')}")
kw_saved = saved.get("extracted_keywords")
if kw_saved:
    print(f"  Keywords saved: {kw_saved[:5]}...")
print(f"  Has canonical repr: {bool(saved.get('canonical_representation'))}")
print(f"  Has understanding: {bool(saved.get('understanding'))}")
print()

# ──── Test 7: Error handling — invalid project ────
print("=" * 60)
print("TEST 7: Error Handling — Invalid Input")
r = httpx.post(f"{BASE}/api/projects", json={"title": "Hi", "description": "short"})
print(f"  Status (should be 422): {r.status_code}")
print()

# ──── Test 8: Error handling — not found ────
print("=" * 60)
print("TEST 8: Error Handling — Not Found")
r = httpx.get(f"{BASE}/api/projects/nonexistent-id")
print(f"  Status (should be 404): {r.status_code}")
print()

print("=" * 60)
print("ALL PHASE B TESTS COMPLETED!")
print("=" * 60)
