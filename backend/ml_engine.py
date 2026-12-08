import math
from db import get_all_foods, get_food_by_id

def calculate_bmr(weight_kg: float, height_cm: float, age: int, gender: str) -> float:
    """
    Calculates Basal Metabolic Rate using the clinically validated Mifflin-St Jeor equation.
    """
    gender_lower = gender.lower().strip()
    if gender_lower in ["male", "m"]:
        # BMR = 10 * W + 6.25 * H - 5 * A + 5
        bmr = (10.0 * weight_kg) + (6.25 * height_cm) - (5.0 * age) + 5.0
    else:
        # BMR = 10 * W + 6.25 * H - 5 * A - 161
        bmr = (10.0 * weight_kg) + (6.25 * height_cm) - (5.0 * age) - 161.0
    return round(bmr, 1)

def calculate_tdee(bmr: float, activity_level: str) -> float:
    """
    Calculates Total Daily Energy Expenditure by applying physical activity multipliers.
    """
    multipliers = {
        "sedentary": 1.2,        # Little or no exercise, desk job
        "light": 1.375,          # Light exercise 1-3 days/week
        "moderate": 1.55,        # Moderate exercise 3-5 days/week
        "active": 1.725,         # Heavy exercise 6-7 days/week
        "very_active": 1.9       # Very intense physical training or physical job
    }
    factor = multipliers.get(activity_level.lower().strip(), 1.375)
    return round(bmr * factor, 1)

def calculate_macro_targets(tdee: float, goal: str, weight_kg: float) -> dict:
    """
    Computes personalized daily calories and macronutrient splits based on clinical sports nutrition targets.
    """
    goal_key = goal.lower().strip()

    if goal_key in ["fat_loss", "weight_loss"]:
        target_calories = max(1200.0, round(tdee - 450.0))
        # High protein during deficit to spare lean muscle mass: 2.0g per kg
        protein_g = round(weight_kg * 2.0)
        # Healthy dietary fats: 25% of total calories
        fat_calories = target_calories * 0.25
        fat_g = round(fat_calories / 9.0)
        # Remainder in complex carbohydrates
        carb_calories = target_calories - (protein_g * 4.0) - fat_calories
        carbs_g = max(40.0, round(carb_calories / 4.0))

    elif goal_key in ["muscle_gain", "hypertrophy"]:
        target_calories = round(tdee + 350.0)
        # Optimal hypertrophic protein: 2.2g per kg
        protein_g = round(weight_kg * 2.2)
        # Fats: 25% of calories
        fat_calories = target_calories * 0.25
        fat_g = round(fat_calories / 9.0)
        # Carbs provide glycogen fuel for training volume
        carb_calories = target_calories - (protein_g * 4.0) - fat_calories
        carbs_g = max(100.0, round(carb_calories / 4.0))

    elif goal_key in ["keto", "ketogenic"]:
        target_calories = round(tdee - 200.0)
        # Very low carb (< 30g net carbs)
        carbs_g = 25.0
        # Moderate protein: 25%
        protein_g = round((target_calories * 0.25) / 4.0)
        # High fat: ~70%
        fat_g = round((target_calories * 0.70) / 9.0)

    elif goal_key in ["diabetic_care", "diabetes"]:
        target_calories = round(tdee - 250.0)
        # 40% low-GI carbs, 25% protein, 35% monounsaturated fats
        protein_g = round((target_calories * 0.25) / 4.0)
        fat_g = round((target_calories * 0.35) / 9.0)
        carbs_g = round((target_calories * 0.40) / 4.0)

    else: # maintenance / balanced
        target_calories = round(tdee)
        # Balanced 25% protein, 50% carbs, 25% fat
        protein_g = round((target_calories * 0.25) / 4.0)
        carbs_g = round((target_calories * 0.50) / 4.0)
        fat_g = round((target_calories * 0.25) / 9.0)

    fiber_g = round(max(28.0, (target_calories / 1000.0) * 14.0))

    return {
        "target_calories": target_calories,
        "protein_g": protein_g,
        "carbs_g": carbs_g,
        "fat_g": fat_g,
        "fiber_g": fiber_g,
        "macro_calories": {
            "protein_kcal": round(protein_g * 4.0),
            "carbs_kcal": round(carbs_g * 4.0),
            "fat_kcal": round(fat_g * 9.0)
        }
    }

def euclidean_distance(v1: list, v2: list, weights: list = None) -> float:
    """
    Computes weighted Euclidean distance between two nutrient vectors.
    """
    if weights is None:
        weights = [1.0] * len(v1)
    return math.sqrt(sum(w * ((a - b) ** 2) for a, b, w in zip(v1, v2, weights)))

def get_filtered_foods(diet_preference: str = "all", allergies: list = None) -> list:
    """
    Retrieves foods satisfying hard constraints: diet type and allergen avoidance.
    """
    all_foods = get_all_foods()

    filtered = []
    diet_pref = diet_preference.lower().strip()
    allergies = [a.lower().strip() for a in (allergies or []) if a.strip()]

    for f in all_foods:
        # Check diet type constraint
        food_diet = f["diet_type"].lower()
        if diet_pref == "vegan" and food_diet != "vegan":
            continue
        if diet_pref in ["vegetarian", "veg"] and food_diet not in ["vegetarian", "vegan"]:
            continue

        # Check allergen constraints
        food_allergens = [a.strip() for a in f["allergens"].lower().split(",") if a.strip()]
        has_allergen = any(allergy in food_allergens for allergy in allergies)
        if has_allergen:
            continue

        filtered.append(f)

    return filtered

def recommend_meal_plan(target_macros: dict, diet_preference: str = "all", allergies: list = None) -> dict:
    """
    Generates a full day 4-slot meal plan using weighted vector distance matching.
    Slots: Breakfast (25%), Lunch (35%), Dinner (25%), Snack (15%).
    """
    available_foods = get_filtered_foods(diet_preference, allergies)
    if not available_foods:
        # Fallback to all foods if filters are overly restrictive
        available_foods = get_filtered_foods("all", [])

    total_cal = target_macros["target_calories"]
    total_p = target_macros["protein_g"]
    total_c = target_macros["carbs_g"]
    total_f = target_macros["fat_g"]

    slot_configs = [
        {"slot": "Breakfast", "categories": ["breakfast"], "cal_pct": 0.25, "p_pct": 0.25, "c_pct": 0.25, "f_pct": 0.25},
        {"slot": "Lunch", "categories": ["main"], "cal_pct": 0.35, "p_pct": 0.35, "c_pct": 0.35, "f_pct": 0.35},
        {"slot": "Dinner", "categories": ["dinner", "main"], "cal_pct": 0.25, "p_pct": 0.25, "c_pct": 0.25, "f_pct": 0.25},
        {"slot": "Snacks & Booster", "categories": ["snack", "drink"], "cal_pct": 0.15, "p_pct": 0.15, "c_pct": 0.15, "f_pct": 0.15}
    ]

    weights = [0.005, 0.4, 0.2, 0.3] # [cal, protein, carbs, fat] weighting importance
    plan = []
    used_food_ids = set()

    for config in slot_configs:
        target_cal_slot = total_cal * config["cal_pct"]
        target_p_slot = total_p * config["p_pct"]
        target_c_slot = total_c * config["c_pct"]
        target_f_slot = total_f * config["f_pct"]

        target_vec = [target_cal_slot, target_p_slot, target_c_slot, target_f_slot]

        # Candidate pool for this slot
        candidates = [
            f for f in available_foods 
            if f["category"] in config["categories"] and f["id"] not in used_food_ids
        ]
        if not candidates:
            candidates = [f for f in available_foods if f["category"] in config["categories"]]

        # Rank candidates by weighted Euclidean distance to target vector
        ranked = []
        for food in candidates:
            food_vec = [food["calories"], food["protein_g"], food["carbs_g"], food["fat_g"]]
            dist = euclidean_distance(target_vec, food_vec, weights)
            ranked.append((dist, food))

        ranked.sort(key=lambda x: x[0])
        best_match = ranked[0][1] if ranked else available_foods[0]
        used_food_ids.add(best_match["id"])

        # Calculate optimal portion multiplier (between 0.7x and 2.0x)
        raw_scale = target_cal_slot / max(1.0, best_match["calories"])
        scale = round(max(0.7, min(raw_scale, 2.0)), 1)
        scaled_item = dict(best_match)
        scaled_item["portion_multiplier"] = scale
        scaled_item["scaled_serving"] = f"{scale}x ({best_match['serving_size']})" if scale != 1.0 else best_match['serving_size']
        scaled_item["scaled_calories"] = round(best_match["calories"] * scale)
        scaled_item["scaled_protein_g"] = round(best_match["protein_g"] * scale, 1)
        scaled_item["scaled_carbs_g"] = round(best_match["carbs_g"] * scale, 1)
        scaled_item["scaled_fat_g"] = round(best_match["fat_g"] * scale, 1)
        scaled_item["scaled_fiber_g"] = round(best_match["fiber_g"] * scale, 1)

        plan.append({
            "slot": config["slot"],
            "target": {
                "calories": round(target_cal_slot),
                "protein_g": round(target_p_slot, 1),
                "carbs_g": round(target_c_slot, 1),
                "fat_g": round(target_f_slot, 1)
            },
            "item": scaled_item
        })

    # Calculate actual plan totals based on scaled servings
    actual_cal = sum(entry["item"]["scaled_calories"] for entry in plan)
    actual_p = round(sum(entry["item"]["scaled_protein_g"] for entry in plan), 1)
    actual_c = round(sum(entry["item"]["scaled_carbs_g"] for entry in plan), 1)
    actual_f = round(sum(entry["item"]["scaled_fat_g"] for entry in plan), 1)
    actual_fib = round(sum(entry["item"]["scaled_fiber_g"] for entry in plan), 1)

    accuracy = round(max(0.0, 100.0 - (abs(actual_cal - total_cal) / total_cal * 100.0)), 1)

    return {
        "targets": target_macros,
        "meals": plan,
        "totals": {
            "calories": actual_cal,
            "protein_g": actual_p,
            "carbs_g": actual_c,
            "fat_g": actual_f,
            "fiber_g": actual_fib
        },
        "accuracy_score": accuracy
    }

def find_substitutes(food_id: int, diet_preference: str = "all", allergies: list = None, top_k: int = 3) -> list:
    """
    k-NN Nearest Neighbor Food Substitution:
    Given a food item, finds the top_k closest nutritional matches in the same or compatible category.
    """
    original = get_food_by_id(food_id)

    if not original:
        return []
    orig_vec = [original["calories"], original["protein_g"], original["carbs_g"], original["fat_g"]]
    weights = [0.005, 0.4, 0.2, 0.3]

    available = get_filtered_foods(diet_preference, allergies)
    candidates = [f for f in available if f["id"] != original["id"]]

    scored = []
    for food in candidates:
        food_vec = [food["calories"], food["protein_g"], food["carbs_g"], food["fat_g"]]
        dist = euclidean_distance(orig_vec, food_vec, weights)
        # Bonus similarity if category matches
        if food["category"] == original["category"]:
            dist *= 0.8
        scored.append((dist, food))

    scored.sort(key=lambda x: x[0])
    return [item[1] for item in scored[:top_k]]
