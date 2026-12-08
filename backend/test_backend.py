import os
import sys
import tempfile
import uuid
from pathlib import Path

# Add backend directory to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from db import init_db, get_connection
from ml_engine import (
    calculate_bmr, calculate_tdee, calculate_macro_targets,
    recommend_meal_plan, find_substitutes
)
from llm_service import LLMService


def run_tests():
    print("==========================================")
    print("🧪 Running NutriAI Automated Test Suite")
    print("==========================================")

    # Test 1: Database Initialization & Seeding
    print("\n[Test 1] Testing Database & Food Knowledge Base...")
    init_db()
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM foods")
    food_count = cursor.fetchone()[0]
    conn.close()
    assert food_count >= 40, f"Expected >= 40 foods, got {food_count}"
    print(f"✅ Database seeded successfully with {food_count} curated food items.")

    # Test 2: BMR & TDEE Calculations
    print("\n[Test 2] Testing Metabolic Math (Mifflin-St Jeor)...")
    bmr_m = calculate_bmr(75.0, 180.0, 25, "male")
    assert bmr_m == 1755.0, f"Expected 1755.0, got {bmr_m}"

    bmr_f = calculate_bmr(60.0, 165.0, 25, "female")
    assert abs(bmr_f - 1345.2) < 0.2, f"Expected ~1345.2, got {bmr_f}"

    tdee = calculate_tdee(bmr_m, "moderate")
    assert tdee == round(1755.0 * 1.55, 1)
    print(f"✅ BMR Male: {bmr_m} kcal | BMR Female: {bmr_f} kcal | TDEE: {tdee} kcal verified.")

    # Test 3: Macro Targets for Different Goals
    print("\n[Test 3] Testing Macro Target Calculation...")
    targets_fatloss = calculate_macro_targets(2500, "fat_loss", 75.0)
    assert targets_fatloss["target_calories"] == 2050
    assert targets_fatloss["protein_g"] == 150

    targets_hypertrophy = calculate_macro_targets(2500, "muscle_gain", 75.0)
    assert targets_hypertrophy["target_calories"] == 2850
    assert targets_hypertrophy["protein_g"] == 165

    print(f"✅ Fat Loss Target: {targets_fatloss['target_calories']} kcal ({targets_fatloss['protein_g']}g Protein)")
    print(f"✅ Hypertrophy Target: {targets_hypertrophy['target_calories']} kcal ({targets_hypertrophy['protein_g']}g Protein)")

    # Test 4: ML Meal Recommendation & Accuracy
    print("\n[Test 4] Testing k-NN Meal Plan Recommender...")
    plan = recommend_meal_plan(targets_fatloss, diet_preference="vegetarian", allergies=["gluten"])
    assert len(plan["meals"]) == 4, f"Expected 4 meals, got {len(plan['meals'])}"
    for meal in plan["meals"]:
        assert "gluten" not in meal["item"]["allergens"].lower(), f"Gluten found in {meal['item']['name']}"
    print(f"✅ Generated 4-slot plan: {[m['item']['name'] for m in plan['meals']]}")
    print(f"✅ Plan Target: {plan['targets']['target_calories']} kcal | Actual: {plan['totals']['calories']} kcal | Accuracy: {plan['accuracy_score']}%")

    # Test 5: Food Substitution
    print("\n[Test 5] Testing Nearest-Neighbor Food Substitution...")
    substitutes = find_substitutes(1, diet_preference="all", top_k=3)
    assert len(substitutes) > 0, "Expected at least 1 substitute"
    print(f"✅ Top substitutes for Food #1: {[s['name'] for s in substitutes]}")

    # Test 6: LLM Service & Fallback Engine
    print("\n[Test 6] Testing LLM Chat & Natural Food Parsing...")
    chat_resp = LLMService.chat("How much protein should I eat for muscle building?")
    assert "reply" in chat_resp and len(chat_resp["reply"]) > 20
    print(f"✅ Chat response via [{chat_resp['engine']}]: {chat_resp['reply'][:90]}...")

    parse_resp = LLMService.parse_natural_food_log("I had 2 idlis and filter coffee for breakfast")
    assert "items" in parse_resp and len(parse_resp["items"]) >= 1
    assert parse_resp["total_calories"] > 0
    print(f"✅ Natural log parsed: {len(parse_resp['items'])} items, Total: {parse_resp['total_calories']} kcal, {parse_resp['total_protein_g']}g Protein.")

    # Test 7: FastAPI REST Endpoints, Single-Platform SPA & Auth Isolation
    print("\n[Test 7] Testing FastAPI REST Endpoints, SPA Serving & Auth Scoping...")
    from fastapi.testclient import TestClient
    from main import app
    client = TestClient(app)

    r_root = client.get("/")
    assert r_root.status_code == 200 and "NutriAI" in r_root.text

    r_fav = client.get("/favicon.ico")
    assert r_fav.status_code == 204

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["framework"] == "FastAPI"

    # Unauthenticated /api/logs/daily must return 401
    r_unauth_logs = client.get("/api/logs/daily")
    assert r_unauth_logs.status_code == 401, f"Expected 401, got {r_unauth_logs.status_code}"

    # Register two distinct users and verify strict data isolation
    uid = uuid.uuid4().hex[:8]
    u1 = client.post("/api/auth/register", json={"email": f"u1_{uid}@test.com", "password": "Password123", "name": "User One"})
    u2 = client.post("/api/auth/register", json={"email": f"u2_{uid}@test.com", "password": "Password123", "name": "User Two"})
    assert u1.status_code == 200 and u2.status_code == 200
    t1 = u1.json()["token"]
    t2 = u2.json()["token"]

    r_me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {t1}"})
    assert r_me.status_code == 200 and r_me.json()["user"]["email"] == f"u1_{uid}@test.com"

    # User 1 logs an item
    r_log1 = client.post(
        "/api/log/natural",
        json={"text": "2 idlis and coffee"},
        headers={"Authorization": f"Bearer {t1}"},
    )
    assert r_log1.status_code == 200 and r_log1.json()["persisted"] is True

    # User 1 sees logs; User 2 sees 0 logs
    r_u1_logs = client.get("/api/logs/daily", headers={"Authorization": f"Bearer {t1}"})
    r_u2_logs = client.get("/api/logs/daily", headers={"Authorization": f"Bearer {t2}"})
    assert r_u1_logs.status_code == 200 and len(r_u1_logs.json()["logs"]) >= 1
    assert r_u2_logs.status_code == 200 and len(r_u2_logs.json()["logs"]) == 0

    r_profile = client.post("/api/profile/calculate", json={
        "age": 22, "gender": "female", "height_cm": 165, "weight_kg": 58, "activity_level": "moderate", "goal": "fat_loss"
    })
    assert r_profile.status_code == 200 and r_profile.json()["persisted"] is False

    r_plan_api = client.post("/api/recommend-plan", json={
        "age": 22, "gender": "female", "height_cm": 165, "weight_kg": 58, "activity_level": "moderate", "goal": "fat_loss", "diet_preference": "vegetarian", "allergies": []
    })
    assert r_plan_api.status_code == 200
    assert r_plan_api.json()["accuracy_score"] >= 95.0

    print("✅ FastAPI /, /api/health, JWT auth, strict user log isolation, and /api/recommend-plan passed!")

    print("\n==========================================")
    print("🎉 ALL 7 FASTAPI & ML MODULE TESTS PASSED!")
    print("==========================================")


if __name__ == "__main__":
    run_tests()
