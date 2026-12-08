import sys
from pathlib import Path
from typing import List, Optional, Dict, Any

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from config import (
    HOST,
    PORT,
    DEBUG,
    ENABLE_DOCS,
    SERVE_FRONTEND,
    FRONTEND_DIR,
    ALLOWED_ORIGINS,
    CORS_ORIGIN_REGEX,
    IS_OPENAI_AVAILABLE,
    OPENAI_MODEL,
)
from db import (
    init_db,
    get_db_engine,
    create_user,
    get_user_by_email,
    get_user_by_id,
    list_foods_filtered,
    save_user_profile,
    save_chat_exchange,
    get_chat_history,
    save_daily_logs,
    get_daily_logs_for_user,
)
from auth import (
    hash_password,
    verify_password,
    create_access_token,
    verify_access_token,
)
from ml_engine import (
    calculate_bmr,
    calculate_tdee,
    calculate_macro_targets,
    recommend_meal_plan,
    find_substitutes,
)
from llm_service import LLMService

# Initialize Database Schema & Seed Data
init_db()

# Initialize FastAPI Application
app = FastAPI(
    title="NutriAI REST API",
    description="Precision Anthropometric Nutrition & Metabolic Optimization Service",
    version="1.0.0",
    docs_url="/docs" if ENABLE_DOCS else None,
    redoc_url="/redoc" if ENABLE_DOCS else None,
)

# Configure CORS using explicit origins (plus optional regex for preview domains)
allow_wildcard = "*" in ALLOWED_ORIGINS
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_origin_regex=CORS_ORIGIN_REGEX,
    allow_credentials=not allow_wildcard,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- AUTH DEPENDENCY HELPERS ---

def get_optional_user(request: Request) -> Optional[Dict[str, Any]]:
    """Extracts authenticated user from Bearer token if supplied and valid."""
    auth_header = request.headers.get("Authorization", "")
    if not auth_header.startswith("Bearer "):
        return None
    token = auth_header.split(" ", 1)[1].strip()
    payload = verify_access_token(token)
    if not payload or "sub" not in payload:
        return None
    try:
        return get_user_by_id(int(payload["sub"]))
    except (ValueError, TypeError):
        return None


def require_current_user(request: Request) -> Dict[str, Any]:
    """Enforces a valid Bearer JWT and returns the authenticated user record."""
    auth_header = request.headers.get("Authorization", "")
    if not auth_header.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing or malformed Authorization header")

    token = auth_header.split(" ", 1)[1].strip()
    payload = verify_access_token(token)
    if not payload:
        raise HTTPException(status_code=401, detail="Invalid or expired token")

    user = get_user_by_id(int(payload["sub"]))
    if not user:
        raise HTTPException(status_code=404, detail="User account not found")
    return user


# --- PYDANTIC REQUEST & RESPONSE MODELS ---

class ProfileRequest(BaseModel):
    name: Optional[str] = "Guest"
    age: int = Field(default=22, ge=10, le=100)
    gender: str = Field(default="female")
    height_cm: float = Field(default=165.0, ge=100.0, le=250.0)
    weight_kg: float = Field(default=58.0, ge=30.0, le=250.0)
    activity_level: str = Field(default="moderate")
    goal: str = Field(default="fat_loss")
    diet_preference: Optional[str] = "all"
    allergies: Optional[List[str]] = []


class RecommendPlanRequest(BaseModel):
    name: Optional[str] = "Guest"
    age: int = Field(default=22, ge=10, le=100)
    gender: str = Field(default="female")
    height_cm: float = Field(default=165.0, ge=100.0, le=250.0)
    weight_kg: float = Field(default=58.0, ge=30.0, le=250.0)
    activity_level: str = Field(default="moderate")
    goal: str = Field(default="fat_loss")
    diet_preference: Optional[str] = "all"
    allergies: Optional[List[str]] = []


class FoodSwapRequest(BaseModel):
    food_id: int
    diet_preference: Optional[str] = "all"
    allergies: Optional[List[str]] = []


class ChatRequest(BaseModel):
    message: str
    history: Optional[List[Dict[str, Any]]] = []


class NaturalLogRequest(BaseModel):
    text: str
    meal_slot: Optional[str] = "Snack"


class RegisterRequest(BaseModel):
    email: str
    password: str
    name: str


class LoginRequest(BaseModel):
    email: str
    password: str


# --- FASTAPI AUTH ROUTE ENDPOINTS ---

@app.post("/api/auth/register", summary="Register New User Account")
async def register_user(req: RegisterRequest):
    """
    Registers a new user, hashes password with PBKDF2, and returns a signed JWT access token.
    """
    email = req.email.strip().lower()
    if not email or "@" not in email:
        raise HTTPException(status_code=400, detail="A valid email address is required")
    if len(req.password) < 6:
        raise HTTPException(status_code=400, detail="Password must be at least 6 characters")
    if not req.name.strip():
        raise HTTPException(status_code=400, detail="Name is required")

    existing = get_user_by_email(email)
    if existing:
        raise HTTPException(status_code=400, detail="An account with this email already exists")

    pwd_hash, salt = hash_password(req.password)
    user = create_user(email, pwd_hash, salt, req.name.strip())
    token = create_access_token(user["id"], user["email"], user["name"])

    return {
        "status": "success",
        "token": token,
        "user": user,
    }


@app.post("/api/auth/login", summary="Authenticate User & Issue JWT")
async def login_user(req: LoginRequest):
    """
    Verifies user credentials and returns a signed JWT access token.
    """
    email = req.email.strip().lower()
    user = get_user_by_email(email)
    if not user or not verify_password(req.password, user["password_hash"], user["salt"]):
        raise HTTPException(status_code=401, detail="Invalid email or password")

    token = create_access_token(user["id"], user["email"], user["name"])
    return {
        "status": "success",
        "token": token,
        "user": {
            "id": user["id"],
            "email": user["email"],
            "name": user["name"],
        },
    }


@app.get("/api/auth/me", summary="Get Authenticated User Profile")
async def get_current_user_endpoint(request: Request):
    """
    Validates JWT token from the Authorization header and returns user details.
    """
    user = require_current_user(request)
    return {
        "status": "success",
        "user": user,
    }


# --- SYSTEM & SCIENTIFIC ROUTE ENDPOINTS ---

@app.get("/api/health", summary="Health Check & System Diagnostics")
async def health_check():
    """
    Returns API health status, active database engine, and current LLM provider mode.
    """
    return {
        "status": "healthy",
        "service": "NutriAI - FastAPI Backend Service",
        "framework": "FastAPI",
        "llm_mode": f"OpenAI ({OPENAI_MODEL})" if IS_OPENAI_AVAILABLE else "Local Intelligent Engine (Offline Mode)",
        "database": f"{get_db_engine()} Connected",
        "docs_enabled": ENABLE_DOCS,
        "version": "1.0.0",
    }


@app.post("/api/profile/calculate", summary="Calculate BMR, TDEE, and Target Macros")
async def calculate_profile(profile: ProfileRequest, request: Request):
    """
    Calculates BMR via Mifflin-St Jeor, derives TDEE, and sets optimal macronutrient splits.
    Persists to database when called with an authenticated JWT session.
    """
    bmr = calculate_bmr(profile.weight_kg, profile.height_cm, profile.age, profile.gender)
    tdee = calculate_tdee(bmr, profile.activity_level)
    targets = calculate_macro_targets(tdee, profile.goal, profile.weight_kg)

    user = get_optional_user(request)
    persisted = False
    if user:
        try:
            save_user_profile(
                user_id=user["id"],
                name=profile.name or user["name"],
                age=profile.age,
                gender=profile.gender,
                height_cm=profile.height_cm,
                weight_kg=profile.weight_kg,
                activity_level=profile.activity_level,
                goal=profile.goal,
                diet_type=profile.diet_preference or "all",
                allergies=profile.allergies or [],
                bmr=bmr,
                tdee=tdee,
                targets=targets,
            )
            persisted = True
        except Exception as e:
            print(f"Error persisting profile: {e}")

    return {
        "status": "success",
        "persisted": persisted,
        "bmr": bmr,
        "tdee": tdee,
        "targets": targets,
    }


@app.post("/api/recommend-plan", summary="Generate AI & k-NN Optimized 4-Slot Meal Plan")
async def get_recommended_plan(req: RecommendPlanRequest):
    """
    Executes multi-constraint filtering and k-NN vector matching to produce
    a balanced 4-slot daily meal plan (Breakfast, Lunch, Dinner, Snack) with LLM clinical rationale.
    """
    bmr = calculate_bmr(req.weight_kg, req.height_cm, req.age, req.gender)
    tdee = calculate_tdee(bmr, req.activity_level)
    targets = calculate_macro_targets(tdee, req.goal, req.weight_kg)

    plan = recommend_meal_plan(targets, req.diet_preference or "all", req.allergies or [])

    profile_summary = {
        "age": req.age,
        "gender": req.gender,
        "goal": req.goal,
        "diet_type": req.diet_preference,
    }
    plan["rationale"] = LLMService.explain_meal_plan(profile_summary, plan)
    plan["bmr"] = bmr
    plan["tdee"] = tdee

    return plan


@app.post("/api/food/swap", summary="Nearest-Neighbor Food Substitution")
async def swap_food_item(req: FoodSwapRequest):
    """
    Finds top 3 closest nutritional matches to the selected food item using weighted Euclidean vector distance.
    """
    substitutes = find_substitutes(req.food_id, req.diet_preference or "all", req.allergies or [], top_k=3)
    return {
        "status": "success",
        "original_food_id": req.food_id,
        "substitutes": substitutes,
    }


@app.post("/api/chat", summary="NutriBot Conversational Dietitian")
async def chat_endpoint(req: ChatRequest, request: Request):
    """
    Processes real-time dietary queries using OpenAI GPT-4o-mini with seamless offline local fallback.
    Persists chat history when authenticated.
    """
    message = req.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="Empty query string")

    result = LLMService.chat(message, req.history)

    user = get_optional_user(request)
    if user:
        try:
            save_chat_exchange(user["id"], message, result["reply"])
            result["persisted"] = True
        except Exception as e:
            print(f"Error saving chat log: {e}")
    else:
        result["persisted"] = False

    return result


@app.get("/api/chat/history", summary="Retrieve Authenticated User Chat History")
async def chat_history_endpoint(request: Request):
    """
    Returns saved chat exchanges for the authenticated user.
    """
    user = require_current_user(request)
    messages = get_chat_history(user["id"], limit=30)
    return {"status": "success", "messages": messages}


@app.post("/api/log/natural", summary="Natural Language Food Intake Logger")
async def natural_language_log(req: NaturalLogRequest, request: Request):
    """
    Translates plain conversational food entries into structured items, portions, and estimated macronutrients.
    Persists records scoped to the authenticated user's ID when signed in.
    """
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Empty food intake text")

    parsed = LLMService.parse_natural_food_log(text)
    user = get_optional_user(request)
    persisted = False

    if user:
        try:
            save_daily_logs(user["id"], req.meal_slot or "Snack", parsed.get("items", []))
            persisted = True
        except Exception as e:
            print(f"Error persisting natural log: {e}")

    parsed["persisted"] = persisted
    return parsed


@app.get("/api/foods", summary="Browse Food Knowledge Base")
async def list_foods(
    category: Optional[str] = Query(None),
    diet_type: Optional[str] = Query(None),
):
    """
    Lists foods from the database with optional category and diet filters.
    """
    foods = list_foods_filtered(category=category, diet_type=diet_type)
    return {"total": len(foods), "foods": foods}


@app.get("/api/logs/daily", summary="Retrieve Daily Intake Log History")
async def get_daily_logs(request: Request):
    """
    Retrieves logged food intake records strictly for the authenticated user.
    """
    user = require_current_user(request)
    logs = get_daily_logs_for_user(user["id"], limit=20)

    total_cals = sum(l["calories"] for l in logs)
    total_p = round(sum(l["protein_g"] for l in logs), 1)
    total_c = round(sum(l["carbs_g"] for l in logs), 1)
    total_f = round(sum(l["fat_g"] for l in logs), 1)

    return {
        "logs": logs,
        "totals": {
            "calories": total_cals,
            "protein_g": total_p,
            "carbs_g": total_c,
            "fat_g": total_f,
        },
    }


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return Response(status_code=204)


# --- SINGLE-PLATFORM FRONTEND STATIC HOSTING ---
if SERVE_FRONTEND and (FRONTEND_DIR / "index.html").exists():
    @app.get("/", include_in_schema=False)
    async def serve_spa_index():
        return FileResponse(FRONTEND_DIR / "index.html")


if __name__ == "__main__":
    import uvicorn

    print(f"Starting NutriAI FastAPI Service on http://{HOST}:{PORT}")
    if ENABLE_DOCS:
        print(f"Interactive Swagger API Docs at http://{HOST}:{PORT}/docs")
    print(f"Database Engine: {get_db_engine()}")
    print(f"Active LLM Mode: {'OpenAI (' + OPENAI_MODEL + ')' if IS_OPENAI_AVAILABLE else 'Local Intelligent Engine (Offline Mode)'}")
    uvicorn.run(app, host=HOST, port=PORT)
