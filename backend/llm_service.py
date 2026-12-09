import os
import json
import re
import urllib.request
import urllib.error
from config import OPENAI_API_KEY, OPENAI_MODEL, IS_OPENAI_AVAILABLE

class LocalIntelligentEngine:
    """
    Offline Intelligent Fallback Engine.
    Ensures 100% reliability, zero downtime, and instant responses during college vivas
    even when no OpenAI API key is supplied or when internet is disconnected.
    """

    @staticmethod
    def chat(user_message: str) -> dict:
        msg = user_message.lower().strip()

        if any(w in msg for w in ["protein", "muscle", "hypertrophy", "powder", "whey"]):
            reply = (
                "For optimal muscle protein synthesis (MPS) and lean mass retention, aim for "
                "1.6g to 2.2g of protein per kg of body weight daily. Ensure you consume 25-35g "
                "of high-leucine protein (like eggs, paneer, tofu, soya chunks, or whey isolate) "
                "every 3 to 4 hours to maximize anabolic response throughout the day."
            )
        elif any(w in msg for w in ["weight loss", "fat loss", "cut", "slim", "belly fat"]):
            reply = (
                "Sustained fat loss requires a moderate caloric deficit of 350-500 kcal below your TDEE. "
                "Prioritize high-volume, fiber-rich foods (vegetable stir-fries, sprouts, dal, oats) "
                "which expand in the stomach and trigger satiety peptides (GLP-1 and PYY). Avoid liquid "
                "calories and maintain high protein intake to preserve lean muscle tissue."
            )
        elif any(w in msg for w in ["diabetes", "sugar", "diabetic", "glucose", "insulin"]):
            reply = (
                "For glycemic stability, pair carbohydrates with dietary fiber and healthy fats to slow "
                "gastric emptying and blunt postprandial glucose spikes. Emphasize low Glycemic Index (GI < 55) "
                "options such as ragi, steel-cut oats, moong dal chilla, and leafy greens. Avoid refined flours "
                "(maida) and sugary beverages."
            )
        elif any(w in msg for w in ["keto", "ketogenic", "low carb", "carbs"]):
            reply = (
                "On a ketogenic or low-carb protocol, limit net carbohydrates to under 25-30g per day. "
                "Focus on healthy monounsaturated and saturated fats (avocado, olive oil, paneer, nuts, seeds) "
                "and moderate protein. Ensure adequate electrolyte supplementation (sodium, potassium, magnesium) "
                "to prevent the keto-flu during metabolic adaptation."
            )
        elif any(w in msg for w in ["snack", "hungry", "evening", "craving", "munch"]):
            reply = (
                "Great smart snacking choices under 150 kcal with good satiety include: "
                "1) Roasted Makhana (foxnuts) seasoned with turmeric and pinch of salt, "
                "2) Sprouted Moong Chaat with lemon and cucumber, "
                "3) A handful of roasted chana (chickpeas), or "
                "4) 3 boiled egg whites. These keep blood sugar steady without calorie surplus."
            )
        elif any(w in msg for w in ["water", "hydration", "drink"]):
            reply = (
                "Hydration is critical for cellular metabolic rate, digestion, and cognitive focus. "
                "Aim for 35ml of water per kg of bodyweight (typically 2.5 to 3.5 liters/day). "
                "Tender coconut water and chilled spiced buttermilk (chaas) are wonderful natural electrolyte sources!"
            )
        elif any(w in msg for w in ["swap", "substitute", "replace"]):
            reply = (
                "You can use our 1-click 'Swap' button right on any meal card! The ML engine evaluates "
                "macronutrient vector similarity and finds items with comparable calories and protein splits."
            )
        else:
            reply = (
                "NutriAI is designed to give you scientifically calibrated nutritional guidance. "
                "Your daily meal plan has been aligned with your calculated Basal Metabolic Rate (BMR) "
                "and Total Daily Energy Expenditure (TDEE). Feel free to ask about protein targets, "
                "smart substitutions, or meal timing!"
            )

        return {
            "reply": reply,
            "engine": "Local Intelligent Engine (Offline Mode)",
            "status": "success"
        }

    @staticmethod
    def explain_plan(profile: dict, plan: dict) -> str:
        goal = profile.get("goal", "balanced").replace("_", " ").title()
        cal = plan.get("totals", {}).get("calories", 0)
        p = plan.get("totals", {}).get("protein_g", 0)
        c = plan.get("totals", {}).get("carbs_g", 0)
        f = plan.get("totals", {}).get("fat_g", 0)

        return (
            f"**Personalized Rationale for {goal}**: This curated meal plan delivers "
            f"**{cal} kcal** calibrated to your energy requirements with a macronutrient split of "
            f"**{p}g Protein**, **{c}g Carbs**, and **{f}g Healthy Fats**. "
            f"Breakfast provides sustained low-GI carbohydrates for cognitive alertness; lunch combines complex "
            f"legumes and grains for sustained glycogen storage; and dinner emphasizes easily digestible "
            f"amino acids to support nighttime tissue repair without nocturnal insulin surges."
        )

    @staticmethod
    def parse_food(text: str) -> dict:
        text_lower = text.lower()
        items = []

        # Knowledge dictionary for instant offline parsing
        food_lookup = {
            "idli": {"name": "Idli with Chutney", "cal": 150, "p": 5.0, "c": 30.0, "f": 1.5, "portion": "2 pieces"},
            "dosa": {"name": "Masala Dosa", "cal": 290, "p": 6.0, "c": 42.0, "f": 11.0, "portion": "1 medium"},
            "rice": {"name": "Steamed Rice", "cal": 200, "p": 4.0, "c": 45.0, "f": 0.5, "portion": "1 cup"},
            "dal": {"name": "Yellow Dal Tadka", "cal": 180, "p": 10.0, "c": 26.0, "f": 4.0, "portion": "1 bowl"},
            "roti": {"name": "Whole Wheat Roti / Phulka", "cal": 110, "p": 3.5, "c": 22.0, "f": 1.0, "portion": "1 piece"},
            "chapati": {"name": "Whole Wheat Chapati", "cal": 110, "p": 3.5, "c": 22.0, "f": 1.0, "portion": "1 piece"},
            "paneer": {"name": "Paneer Dish", "cal": 280, "p": 16.0, "c": 8.0, "f": 20.0, "portion": "1 serving (150g)"},
            "chicken": {"name": "Chicken Breast / Curry", "cal": 300, "p": 35.0, "c": 5.0, "f": 12.0, "portion": "1 serving (150g)"},
            "egg": {"name": "Boiled / Scrambled Eggs", "cal": 155, "p": 13.0, "c": 1.1, "f": 11.0, "portion": "2 eggs"},
            "coffee": {"name": "Filter Coffee with Milk", "cal": 75, "p": 2.5, "c": 8.0, "f": 3.5, "portion": "1 cup"},
            "tea": {"name": "Chai / Tea with Milk", "cal": 65, "p": 2.0, "c": 9.0, "f": 2.5, "portion": "1 cup"},
            "salad": {"name": "Fresh Garden Veggie Salad", "cal": 90, "p": 2.5, "c": 14.0, "f": 2.0, "portion": "1 bowl"},
            "apple": {"name": "Fresh Apple", "cal": 95, "p": 0.5, "c": 25.0, "f": 0.3, "portion": "1 medium apple"},
            "banana": {"name": "Fresh Banana", "cal": 105, "p": 1.3, "c": 27.0, "f": 0.4, "portion": "1 medium"},
            "oats": {"name": "Oatmeal with Milk", "cal": 240, "p": 9.0, "c": 38.0, "f": 5.0, "portion": "1 bowl"},
            "curd": {"name": "Fresh Homemade Curd (Yogurt)", "cal": 120, "p": 6.0, "c": 8.0, "f": 7.0, "portion": "1 cup"}
        }

        # Multiplier check
        multiplier = 1
        numbers = re.findall(r'\b([1-9])\b', text)
        if numbers:
            multiplier = min(int(numbers[0]), 5)

        for key, val in food_lookup.items():
            if key in text_lower:
                items.append({
                    "name": val["name"],
                    "portion": f"{multiplier}x {val['portion']}" if multiplier > 1 else val["portion"],
                    "calories": round(val["cal"] * (multiplier if key in ["roti", "chapati", "egg", "idli"] else 1)),
                    "protein_g": round(val["p"] * (multiplier if key in ["roti", "chapati", "egg", "idli"] else 1), 1),
                    "carbs_g": round(val["c"] * (multiplier if key in ["roti", "chapati", "egg", "idli"] else 1), 1),
                    "fat_g": round(val["f"] * (multiplier if key in ["roti", "chapati", "egg", "idli"] else 1), 1)
                })

        if not items:
            items.append({
                "name": text[:40],
                "portion": "1 standard portion",
                "calories": 250,
                "protein_g": 10.0,
                "carbs_g": 35.0,
                "fat_g": 7.0
            })

        total_cals = sum(i["calories"] for i in items)
        total_p = round(sum(i["protein_g"] for i in items), 1)
        total_c = round(sum(i["carbs_g"] for i in items), 1)
        total_f = round(sum(i["fat_g"] for i in items), 1)

        return {
            "items": items,
            "total_calories": total_cals,
            "total_protein_g": total_p,
            "total_carbs_g": total_c,
            "total_fat_g": total_f,
            "engine": "Local Heuristic NLP Parser",
            "insights": f"Logged {len(items)} item(s) totaling ~{total_cals} kcal. Balanced with {total_p}g protein."
        }

class LLMService:
    @classmethod
    def call_openai_chat(cls, messages: list, temperature: float = 0.7) -> str:
        """
        Direct HTTP invocation of OpenAI Chat Completion without requiring third-party SDKs.
        """
        url = "https://api.openai.com/v1/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {OPENAI_API_KEY}"
        }
        payload = {
            "model": OPENAI_MODEL,
            "messages": messages,
            "temperature": temperature
        }

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST"
        )

        with urllib.request.urlopen(req, timeout=12) as response:
            result = json.loads(response.read().decode("utf-8"))
            return result["choices"][0]["message"]["content"]

    @classmethod
    def chat(cls, user_message: str, history: list = None) -> dict:
        """
        Dual-mode chat: Calls OpenAI if available, otherwise seamlessly falls back to Local Engine.
        """
        if IS_OPENAI_AVAILABLE:
            try:
                system_prompt = (
                    "You are NutriAI, an expert clinical dietitian and sports nutritionist assistant. "
                    "Provide evidence-based, encouraging, and actionable dietary advice. "
                    "Keep answers crisp, well-structured with bullet points, under 150 words, and do not use emojis."
                )
                messages = [{"role": "system", "content": system_prompt}]
                if history:
                    for h in history[-4:]:
                        messages.append({"role": h.get("role", "user"), "content": h.get("content", "")})
                messages.append({"role": "user", "content": user_message})

                reply = cls.call_openai_chat(messages)
                return {
                    "reply": reply,
                    "engine": f"OpenAI ({OPENAI_MODEL})",
                    "status": "success"
                }
            except Exception as e:
                # Graceful fallback on network error, invalid key, or rate limit
                res = LocalIntelligentEngine.chat(user_message)
                res["fallback_notice"] = f"OpenAI connection error ({str(e)[:50]}...); routed via Local Intelligent Engine."
                return res
        else:
            return LocalIntelligentEngine.chat(user_message)

    @classmethod
    def explain_meal_plan(cls, profile: dict, plan: dict) -> str:
        """
        Dual-mode plan explanation.
        """
        if IS_OPENAI_AVAILABLE:
            try:
                prompt = (
                    f"User Profile: Age {profile.get('age')}, Goal: {profile.get('goal')}, "
                    f"Diet: {profile.get('diet_type')}.\n"
                    f"Meal Plan Summary: Total {plan.get('totals', {}).get('calories')} kcal, "
                    f"Protein: {plan.get('totals', {}).get('protein_g')}g, "
                    f"Carbs: {plan.get('totals', {}).get('carbs_g')}g, "
                    f"Fat: {plan.get('totals', {}).get('fat_g')}g.\n"
                    f"Meals: {[m['item']['name'] for m in plan.get('meals', [])]}.\n"
                    "Write a 2-3 sentence personalized dietary rationale explaining why this plan supports their goal. Use plain clinical prose without emojis."
                )
                messages = [
                    {"role": "system", "content": "You are NutriAI Clinical Nutritionist."},
                    {"role": "user", "content": prompt}
                ]
                return cls.call_openai_chat(messages, temperature=0.5)
            except Exception:
                return LocalIntelligentEngine.explain_plan(profile, plan)
        else:
            return LocalIntelligentEngine.explain_plan(profile, plan)

    @classmethod
    def parse_natural_food_log(cls, text: str) -> dict:
        """
        Dual-mode natural language food intake parser.
        """
        if IS_OPENAI_AVAILABLE:
            try:
                prompt = (
                    f"Parse the following food intake description: '{text}'.\n"
                    "Return ONLY valid JSON matching this schema:\n"
                    "{\n"
                    "  \"items\": [{\"name\": \"...\", \"portion\": \"...\", \"calories\": 0, \"protein_g\": 0, \"carbs_g\": 0, \"fat_g\": 0}],\n"
                    "  \"total_calories\": 0,\n"
                    "  \"total_protein_g\": 0,\n"
                    "  \"total_carbs_g\": 0,\n"
                    "  \"total_fat_g\": 0,\n"
                    "  \"insights\": \"...\"\n"
                    "}"
                )
                messages = [
                    {"role": "system", "content": "You are a nutritional data extraction engine. Always output pure JSON."},
                    {"role": "user", "content": prompt}
                ]
                raw = cls.call_openai_chat(messages, temperature=0.2)
                # Clean code blocks if present
                clean = re.sub(r"^```json\s*|\s*```$", "", raw.strip(), flags=re.MULTILINE)
                data = json.loads(clean)
                data["engine"] = f"OpenAI ({OPENAI_MODEL})"
                return data
            except Exception:
                return LocalIntelligentEngine.parse_food(text)
        else:
            return LocalIntelligentEngine.parse_food(text)
