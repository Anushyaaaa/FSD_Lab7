import os
import secrets
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent


def load_env_file():
    """
    Loads environment variables from local .env files without third-party dependencies.
    Never loads .env.example so placeholder/template values are never treated as active config.
    """
    candidate_files = [
        BASE_DIR / ".env",
        PROJECT_ROOT / ".env",
    ]
    for env_path in candidate_files:
        if env_path.exists():
            try:
                with open(env_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line or line.startswith("#") or "=" not in line:
                            continue
                        key, val = line.split("=", 1)
                        key = key.strip()
                        val = val.strip().strip('"').strip("'").strip()
                        if key and key not in os.environ:
                            os.environ[key] = val
            except Exception as e:
                print(f"Error loading {env_path}: {e}")


load_env_file()

# Server configuration
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", 8000))
DEBUG = os.getenv("DEBUG", "False").lower() in ("true", "1", "yes")
ENABLE_DOCS = os.getenv("ENABLE_DOCS", "True" if DEBUG else "False").lower() in ("true", "1", "yes")
SERVE_FRONTEND = os.getenv("SERVE_FRONTEND", "True").lower() in ("true", "1", "yes")
FRONTEND_DIR = PROJECT_ROOT / "frontend"

# Database configuration (PostgreSQL DATABASE_URL in cloud, SQLite fallback locally)
_raw_db_url = os.getenv("DATABASE_URL", "").strip()
if _raw_db_url.startswith("postgres://"):
    _raw_db_url = _raw_db_url.replace("postgres://", "postgresql://", 1)
DATABASE_URL = _raw_db_url
DATABASE_PATH = os.getenv("DATABASE_PATH", str(BASE_DIR / "nutriai.db"))

# CORS configuration
_default_origins = "http://127.0.0.1:3000,http://localhost:3000,http://127.0.0.1:8000,http://localhost:8000"
ALLOWED_ORIGINS = [
    o.strip().rstrip("/")
    for o in os.getenv("ALLOWED_ORIGINS", _default_origins).split(",")
    if o.strip()
]
CORS_ORIGIN_REGEX = os.getenv("CORS_ORIGIN_REGEX", "").strip() or None

# JWT configuration
_jwt_secret = os.getenv("JWT_SECRET", "").strip()
_invalid_placeholders = {"", "replace-with-strong-random-jwt-secret", "changeme"}
if _jwt_secret in _invalid_placeholders:
    if DEBUG:
        # Ephemeral per-process dev secret when running in debug mode without .env secret
        _jwt_secret = secrets.token_hex(32)
        print("WARNING: JWT_SECRET not set; using ephemeral development secret.")
    else:
        raise RuntimeError(
            "JWT_SECRET environment variable must be set to a strong random value when DEBUG=False."
        )
JWT_SECRET = _jwt_secret.encode("utf-8")

# LLM Configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip().strip('"').strip("'").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
IS_OPENAI_AVAILABLE = bool(
    OPENAI_API_KEY
    and not OPENAI_API_KEY.startswith("your-")
    and len(OPENAI_API_KEY) > 10
)
