import sqlite3
import sys
from pathlib import Path
from typing import Optional, List, Dict, Any

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config import DATABASE_PATH, DATABASE_URL

IS_POSTGRES = bool(DATABASE_URL)

if IS_POSTGRES:
    import psycopg2
    import psycopg2.extras


def get_db_engine() -> str:
    return "PostgreSQL" if IS_POSTGRES else "SQLite"


def _ph(count: int = 1) -> str:
    """Returns SQL parameter placeholders compatible with active DB driver."""
    token = "%s" if IS_POSTGRES else "?"
    return ", ".join([token] * count)


def _single_ph() -> str:
    return "%s" if IS_POSTGRES else "?"


def get_connection():
    if IS_POSTGRES:
        return psycopg2.connect(DATABASE_URL, cursor_factory=psycopg2.extras.RealDictCursor)
    conn = sqlite3.connect(DATABASE_PATH, timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def _ensure_sqlite_column(cursor, table: str, column: str, definition: str):
    cursor.execute(f"PRAGMA table_info({table})")
    cols = [row[1] for row in cursor.fetchall()]
    if column not in cols:
        cursor.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def init_db():
    conn = get_connection()
    cursor = conn.cursor()
    id_col = "SERIAL PRIMARY KEY" if IS_POSTGRES else "INTEGER PRIMARY KEY AUTOINCREMENT"

    # Foods knowledge base
    cursor.execute(f"""
    CREATE TABLE IF NOT EXISTS foods (
        id {id_col},
        name TEXT NOT NULL,
        category TEXT NOT NULL,
        cuisine TEXT NOT NULL,
        serving_size TEXT NOT NULL,
        calories REAL NOT NULL,
        protein_g REAL NOT NULL,
        carbs_g REAL NOT NULL,
        fat_g REAL NOT NULL,
        fiber_g REAL NOT NULL,
        glycemic_index TEXT NOT NULL,
        diet_type TEXT NOT NULL,
        allergens TEXT NOT NULL,
        micros_note TEXT
    );
    """)

    # Users table for JWT authentication
    cursor.execute(f"""
    CREATE TABLE IF NOT EXISTS users (
        id {id_col},
        email TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL,
        salt TEXT NOT NULL,
        name TEXT NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)

    # User biometric profiles (scoped per user_id when authenticated)
    cursor.execute(f"""
    CREATE TABLE IF NOT EXISTS user_profiles (
        id {id_col},
        user_id INTEGER,
        name TEXT DEFAULT 'User',
        age INTEGER,
        gender TEXT,
        height_cm REAL,
        weight_kg REAL,
        activity_level TEXT,
        goal TEXT,
        diet_type TEXT,
        allergies TEXT,
        bmr REAL,
        tdee REAL,
        target_calories REAL,
        target_protein_g REAL,
        target_carbs_g REAL,
        target_fat_g REAL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)

    # Daily meal intake logs (scoped per user_id)
    cursor.execute(f"""
    CREATE TABLE IF NOT EXISTS daily_logs (
        id {id_col},
        user_id INTEGER NOT NULL,
        meal_slot TEXT NOT NULL,
        food_name TEXT NOT NULL,
        portion TEXT,
        calories REAL NOT NULL,
        protein_g REAL NOT NULL,
        carbs_g REAL NOT NULL,
        fat_g REAL NOT NULL,
        logged_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)

    # Chat history (scoped per user_id)
    cursor.execute(f"""
    CREATE TABLE IF NOT EXISTS chat_messages (
        id {id_col},
        user_id INTEGER,
        role TEXT NOT NULL,
        content TEXT NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)

    if not IS_POSTGRES:
        _ensure_sqlite_column(cursor, "user_profiles", "user_id", "INTEGER")
        _ensure_sqlite_column(cursor, "chat_messages", "user_id", "INTEGER")

    conn.commit()

    # Seed foods if empty
    cursor.execute("SELECT COUNT(*) AS cnt FROM foods")
    row = cursor.fetchone()
    count = row["cnt"] if isinstance(row, dict) or hasattr(row, "keys") else row[0]
    if count == 0:
        seed_foods(conn)

    conn.close()


def create_user(email: str, password_hash: str, salt: str, name: str) -> dict:
    conn = get_connection()
    cursor = conn.cursor()
    clean_email = email.lower().strip()
    clean_name = name.strip()
    if IS_POSTGRES:
        cursor.execute(
            "INSERT INTO users (email, password_hash, salt, name) VALUES (%s, %s, %s, %s) RETURNING id",
            (clean_email, password_hash, salt, clean_name),
        )
        user_id = cursor.fetchone()["id"]
    else:
        cursor.execute(
            "INSERT INTO users (email, password_hash, salt, name) VALUES (?, ?, ?, ?)",
            (clean_email, password_hash, salt, clean_name),
        )
        user_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return {"id": user_id, "email": clean_email, "name": clean_name}


def get_user_by_email(email: str) -> Optional[dict]:
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        f"SELECT * FROM users WHERE email = {_single_ph()}",
        (email.lower().strip(),),
    )
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None


def get_user_by_id(user_id: int) -> Optional[dict]:
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        f"SELECT id, email, name, created_at FROM users WHERE id = {_single_ph()}",
        (user_id,),
    )
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None


def get_all_foods() -> List[Dict[str, Any]]:
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM foods")
    rows = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return rows


def get_food_by_id(food_id: int) -> Optional[Dict[str, Any]]:
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(f"SELECT * FROM foods WHERE id = {_single_ph()}", (food_id,))
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None


def list_foods_filtered(category: Optional[str] = None, diet_type: Optional[str] = None) -> List[Dict[str, Any]]:
    conn = get_connection()
    cursor = conn.cursor()
    query = "SELECT * FROM foods WHERE 1=1"
    params: List[Any] = []
    p = _single_ph()

    if category:
        query += f" AND category = {p}"
        params.append(category)
    if diet_type:
        query += f" AND diet_type = {p}"
        params.append(diet_type)

    query += " ORDER BY category, name"
    cursor.execute(query, tuple(params))
    foods = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return foods


def save_user_profile(
    user_id: int,
    name: str,
    age: int,
    gender: str,
    height_cm: float,
    weight_kg: float,
    activity_level: str,
    goal: str,
    diet_type: str,
    allergies: List[str],
    bmr: float,
    tdee: float,
    targets: Dict[str, Any],
) -> None:
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        f"""
        INSERT INTO user_profiles (
            user_id, name, age, gender, height_cm, weight_kg, activity_level,
            goal, diet_type, allergies, bmr, tdee, target_calories,
            target_protein_g, target_carbs_g, target_fat_g
        ) VALUES ({_ph(16)})
        """,
        (
            user_id,
            name,
            age,
            gender,
            height_cm,
            weight_kg,
            activity_level,
            goal,
            diet_type,
            ",".join(allergies or []),
            bmr,
            tdee,
            targets["target_calories"],
            targets["protein_g"],
            targets["carbs_g"],
            targets["fat_g"],
        ),
    )
    conn.commit()
    conn.close()


def save_chat_exchange(user_id: int, user_message: str, assistant_reply: str) -> None:
    conn = get_connection()
    cursor = conn.cursor()
    p = _ph(3)
    cursor.execute(f"INSERT INTO chat_messages (user_id, role, content) VALUES ({p})", (user_id, "user", user_message))
    cursor.execute(f"INSERT INTO chat_messages (user_id, role, content) VALUES ({p})", (user_id, "assistant", assistant_reply))
    conn.commit()
    conn.close()


def get_chat_history(user_id: int, limit: int = 30) -> List[Dict[str, Any]]:
    conn = get_connection()
    cursor = conn.cursor()
    p = _single_ph()
    cursor.execute(
        f"SELECT role, content, created_at FROM chat_messages WHERE user_id = {p} ORDER BY id DESC LIMIT {p}",
        (user_id, limit),
    )
    rows = [dict(row) for row in cursor.fetchall()]
    conn.close()
    rows.reverse()
    return rows


def save_daily_logs(user_id: int, meal_slot: str, items: List[Dict[str, Any]]) -> None:
    conn = get_connection()
    cursor = conn.cursor()
    placeholders = _ph(8)
    for item in items:
        cursor.execute(
            f"""
            INSERT INTO daily_logs (user_id, meal_slot, food_name, portion, calories, protein_g, carbs_g, fat_g)
            VALUES ({placeholders})
            """,
            (
                user_id,
                meal_slot,
                item["name"],
                item.get("portion", "1 serving"),
                item["calories"],
                item["protein_g"],
                item["carbs_g"],
                item["fat_g"],
            ),
        )
    conn.commit()
    conn.close()


def get_daily_logs_for_user(user_id: int, limit: int = 20) -> List[Dict[str, Any]]:
    conn = get_connection()
    cursor = conn.cursor()
    p = _single_ph()
    cursor.execute(
        f"SELECT * FROM daily_logs WHERE user_id = {p} ORDER BY logged_at DESC, id DESC LIMIT {p}",
        (user_id, limit),
    )
    logs = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return logs


def seed_foods(conn):
    cursor = conn.cursor()
    foods = [
        # --- BREAKFAST ITEMS ---
        ("Idli with Sambar & Chutney", "breakfast", "South Indian", "2 idlis + 1 cup sambar", 180, 7.0, 34.0, 2.0, 4.5, "Low", "vegetarian", "none", "Fermented bio-available B-vitamins, gut friendly"),
        ("Masala Dosa", "breakfast", "South Indian", "1 medium dosa", 290, 6.0, 42.0, 11.0, 3.2, "Medium", "vegetarian", "dairy", "Rich in complex carbs with potato potassium"),
        ("Moong Dal Chilla (Pancakes)", "breakfast", "North Indian", "2 chillas (150g)", 220, 14.0, 26.0, 6.0, 5.0, "Low", "vegan", "none", "High lean plant protein, ideal for weight loss"),
        ("Vegetable Poha", "breakfast", "North Indian", "1 medium bowl (180g)", 240, 4.5, 42.0, 6.5, 3.5, "Medium", "vegan", "peanuts", "Iron-rich flattened rice with antioxidants"),
        ("Rava Vegetable Upma", "breakfast", "South Indian", "1 medium bowl (200g)", 210, 5.0, 36.0, 5.0, 3.8, "Medium", "vegetarian", "gluten", "Sustained morning energy release"),
        ("Rolled Oats Porridge with Chia & Berries", "breakfast", "Continental", "1 bowl (250g)", 280, 11.0, 44.0, 7.0, 8.0, "Low", "vegan", "none", "Beta-glucan soluble fiber reduces LDL cholesterol"),
        ("Scrambled Eggs with Spinach & Toast", "breakfast", "Continental", "2 whole eggs + 1 slice sourdough", 310, 18.0, 18.0, 17.0, 3.0, "Low", "non-vegetarian", "gluten, eggs", "Complete amino acid profile + lutein for eye health"),
        ("Egg White Omelette with Mushrooms & Peppers", "breakfast", "Continental", "3 egg whites + veggies", 160, 16.0, 6.0, 5.0, 2.0, "Low", "non-vegetarian", "eggs", "Lean muscle protein with minimal fat"),
        ("Greek Yogurt Parfait with Honey & Walnuts", "breakfast", "Mediterranean", "1 cup (200g)", 250, 19.0, 22.0, 8.5, 2.0, "Low", "vegetarian", "dairy, nuts", "Probiotics + Omega-3 alpha-linolenic acid"),
        ("Avocado Toast on Whole Grain Sourdough", "breakfast", "Continental", "1 thick slice (120g)", 270, 7.0, 28.0, 15.0, 7.5, "Low", "vegan", "gluten", "Monounsaturated heart-healthy oleic acid"),
        ("Appam with Vegetable Stew", "breakfast", "South Indian", "2 appams + 1 bowl stew", 260, 5.5, 40.0, 9.0, 4.0, "Low", "vegan", "none", "Coconut milk lauric acid supports immunity"),
        ("Besan Veggie Cheela with Mint Chutney", "breakfast", "North Indian", "2 medium pancakes", 230, 12.0, 28.0, 7.0, 5.2, "Low", "vegan", "none", "Low-GI chickpea flour stabilizes glucose"),

        # --- LUNCH / MAIN DISHES ---
        ("Dal Tadka with Steamed Brown Rice", "main", "North Indian", "1 cup dal + 1 cup brown rice", 380, 14.0, 68.0, 6.0, 8.5, "Low", "vegan", "none", "Complete complementary plant protein profile"),
        ("Paneer Butter Masala with 2 Whole Wheat Rotis", "main", "North Indian", "150g paneer curry + 2 rotis", 520, 22.0, 48.0, 26.0, 7.0, "Medium", "vegetarian", "dairy, gluten", "High calcium and casein protein"),
        ("Grilled Chicken Breast with Quinoa & Steamed Veggies", "main", "Continental", "150g breast + 100g quinoa", 440, 42.0, 38.0, 9.0, 6.0, "Low", "non-vegetarian", "none", "Lean muscle building gold standard"),
        ("Chole (Chickpeas) with 2 Phulkas & Salad", "main", "North Indian", "1 bowl chole + 2 phulkas", 430, 16.0, 64.0, 11.0, 11.0, "Low", "vegan", "gluten", "Rich in prebiotic fiber and plant iron"),
        ("Rajma Masala with Basmati Rice", "main", "North Indian", "1 cup rajma + 1 cup rice", 460, 17.0, 78.0, 8.0, 12.0, "Low", "vegan", "none", "Complex resistant starch for sustained satiety"),
        ("South Indian Sambar Rice with Beetroot Poriyal", "main", "South Indian", "1 large bowl (300g)", 390, 11.0, 66.0, 8.0, 7.0, "Medium", "vegetarian", "none", "Rich in polyphenols and nitrates from beetroot"),
        ("Tofu Veggie Stir-fry with Brown Rice", "main", "Asian", "150g tofu + veggies + 1 cup rice", 380, 20.0, 46.0, 12.0, 6.5, "Low", "vegan", "soy", "Isoflavones and all 9 essential amino acids"),
        ("Baked Salmon Fillet with Asparagus & Sweet Potato", "main", "Continental", "140g salmon + veggies", 480, 36.0, 32.0, 21.0, 5.5, "Low", "non-vegetarian", "fish", "DHA/EPA Omega-3 fatty acids for cognitive health"),
        ("Palak Paneer with Multigrain Roti", "main", "North Indian", "1 cup palak paneer + 2 rotis", 410, 19.0, 42.0, 18.0, 8.0, "Low", "vegetarian", "dairy, gluten", "Folate, iron, and bio-available calcium"),
        ("Kerala Fish Curry (Kudampuli) with Matta Rice", "main", "South Indian", "1 fillet in curry + 1 cup rice", 430, 28.0, 54.0, 12.0, 4.0, "Low", "non-vegetarian", "fish", "Low mercury lean marine protein with kokum"),
        ("Chicken Biryani (Lean Style) with Cucumber Raita", "main", "North Indian", "1 plate (300g)", 540, 32.0, 62.0, 16.0, 4.5, "Medium", "non-vegetarian", "dairy", "Flavorful lean protein with cooling probiotic raita"),
        ("Soya Chunks Masala with 2 Rotis", "main", "North Indian", "1 bowl soya + 2 rotis", 390, 28.0, 44.0, 9.0, 8.5, "Low", "vegan", "soy, gluten", "Ultra-high plant protein density (52% protein)"),
        ("Mediterranean Lentil & Feta Quinoa Bowl", "main", "Mediterranean", "1 large bowl (280g)", 420, 18.0, 52.0, 14.0, 9.0, "Low", "vegetarian", "dairy", "Zinc, magnesium, and polyphenol-dense"),
        ("Egg Curry (2 Eggs) with Steamed Rice", "main", "South Indian", "2 eggs in gravy + 1 cup rice", 410, 18.0, 50.0, 15.0, 3.5, "Medium", "non-vegetarian", "eggs", "Choline for liver metabolism and cellular health"),
        ("Curd Rice (Thayir Sadam) with Pomegranate", "main", "South Indian", "1 bowl (220g)", 290, 8.0, 44.0, 8.5, 3.0, "Low", "vegetarian", "dairy", "Cooling probiotics for gut microbiome restoration"),
        ("Grilled Paneer Tikka Platter with Mint Chutney", "main", "North Indian", "160g paneer + bell peppers", 360, 24.0, 12.0, 24.0, 4.0, "Low", "vegetarian", "dairy", "Low-carb keto-friendly protein option"),

        # --- DINNER ITEMS ---
        ("Moong Dal Khichdi with Ghee & Curd", "dinner", "North Indian", "1 bowl (250g) + 1/2 cup curd", 340, 13.0, 52.0, 8.0, 6.0, "Low", "vegetarian", "dairy", "Gentle on digestion, promotes restorative sleep"),
        ("Grilled Chicken Salad with Olive Oil Dressing", "dinner", "Continental", "1 large bowl (300g)", 330, 35.0, 12.0, 15.0, 5.0, "Low", "non-vegetarian", "none", "Ultra low carb high satiety lean dinner"),
        ("Stir-Fried Tofu with Broccoli & Garlic", "dinner", "Asian", "200g serving", 260, 19.0, 14.0, 13.0, 5.5, "Low", "vegan", "soy", "Sulforaphane antioxidant from cruciferous broccoli"),
        ("Lauki (Bottle Gourd) Kofta in Light Curry with 2 Phulkas", "dinner", "North Indian", "1 bowl + 2 phulkas", 310, 9.0, 46.0, 9.0, 7.5, "Low", "vegetarian", "gluten", "Hydrating, low-calorie light dinner"),
        ("Clear Chicken & Vegetable Noodle Soup", "dinner", "Asian", "1 large bowl (350ml)", 260, 24.0, 22.0, 6.0, 3.5, "Low", "non-vegetarian", "none", "Collagen and amino acids for overnight recovery"),
        ("Methi (Fenugreek) Thepla with Low-Fat Curd", "dinner", "North Indian", "2 theplas + 1/2 cup curd", 280, 10.0, 38.0, 9.0, 5.0, "Low", "vegetarian", "dairy, gluten", "Fenugreek supports insulin sensitivity"),
        ("Minestrone Vegetable & Bean Soup", "dinner", "Continental", "1 large bowl (300ml)", 220, 11.0, 36.0, 3.5, 7.0, "Low", "vegan", "none", "Fiber-rich detoxifying evening soup"),
        ("Steamed Fish in Banana Leaf with Sauteed Veggies", "dinner", "South Indian", "1 fish fillet + vegetables", 290, 32.0, 10.0, 12.0, 3.5, "Low", "non-vegetarian", "fish", "Anti-inflammatory ginger-turmeric marinade"),
        ("Ragi Mudde with Keerai (Spinach) Sambar", "dinner", "South Indian", "1 ball (150g) + sambar", 320, 9.0, 58.0, 3.0, 9.0, "Low", "vegetarian", "none", "Super-rich in calcium and non-spiking carbs"),
        ("Grilled Cottage Cheese (Paneer) & Vegetable Skewers", "dinner", "Continental", "180g serving", 310, 21.0, 14.0, 18.0, 4.0, "Low", "vegetarian", "dairy", "Keto and diabetic friendly evening option"),

        # --- HEALTHY SNACKS & BOOSTER DRINKS ---
        ("Roasted Chana (Chickpeas)", "snack", "North Indian", "1 handful (40g)", 140, 8.0, 22.0, 2.5, 5.0, "Low", "vegan", "none", "Crunchy low-calorie, high-satiety snacking"),
        ("Sprouted Moong & Pomegranate Chaat", "snack", "Indian", "1 bowl (120g)", 150, 9.0, 26.0, 1.5, 6.0, "Low", "vegan", "none", "High enzyme activity and live vitamins"),
        ("Almonds & Walnuts Trail Mix", "snack", "Continental", "1 small handful (30g)", 180, 5.5, 5.0, 16.0, 3.0, "Low", "vegan", "nuts", "Vitamin E and neuroprotective fatty acids"),
        ("Roasted Makhana (Foxnuts) with Turmeric & Salt", "snack", "North Indian", "2 cups (30g)", 110, 3.0, 21.0, 1.5, 2.5, "Low", "vegan", "none", "Zero cholesterol, low glycemic load snack"),
        ("Whey Protein Isolate Shake in Water", "snack", "Continental", "1 scoop (30g)", 120, 25.0, 2.0, 1.0, 0.5, "Low", "vegetarian", "dairy", "Rapid leucine-triggered muscle protein synthesis"),
        ("Boiled Egg Whites (3 units)", "snack", "Continental", "3 whites (100g)", 50, 11.0, 0.8, 0.2, 0.0, "Low", "non-vegetarian", "eggs", "Pure lean bioavailable albumin protein"),
        ("Peanut Butter on Apple Slices", "snack", "Continental", "1 medium apple + 1 tbsp peanut butter", 180, 4.5, 24.0, 8.0, 4.5, "Low", "vegan", "peanuts", "Satisfies sweet cravings with healthy fats"),
        ("Chia Seed Pudding with Almond Milk", "snack", "Continental", "1 jar (150g)", 160, 5.0, 14.0, 9.0, 7.0, "Low", "vegan", "nuts", "High hydrophilic mucilaginous fiber"),
        ("Tender Coconut Water", "drink", "South Indian", "1 whole nut (250ml)", 45, 1.0, 10.0, 0.2, 1.0, "Low", "vegan", "none", "Natural isotonic electrolytes (Potassium & Magnesium)"),
        ("Green Tea with Lemon & Tulsi", "drink", "Indian", "1 cup (200ml)", 5, 0.2, 0.5, 0.0, 0.0, "Low", "vegan", "none", "EGCG catechins boost resting metabolic rate"),
        ("Warm Turmeric Almond Milk (Golden Milk)", "drink", "Indian", "1 cup (200ml)", 120, 4.0, 11.0, 6.0, 1.5, "Low", "vegan", "nuts", "Curcumin with piperine for cellular anti-inflammation"),
        ("Masala Buttermilk (Chaas) with Mint & Cumin", "drink", "South Indian", "1 tall glass (250ml)", 60, 3.5, 5.0, 2.5, 0.5, "Low", "vegetarian", "dairy", "Cooling digestive with active lactobacillus strains")
    ]

    placeholders = _ph(13)
    cursor.executemany(
        f"""
        INSERT INTO foods (name, category, cuisine, serving_size, calories, protein_g, carbs_g, fat_g, fiber_g, glycemic_index, diet_type, allergens, micros_note)
        VALUES ({placeholders})
        """,
        foods,
    )
    conn.commit()
