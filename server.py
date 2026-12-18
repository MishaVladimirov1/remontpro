import os
import secrets
import time
from collections import defaultdict, deque
from typing import Any, Dict, List, Optional

import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(title="RemontPro AI Gateway", version="1.0.0")

# --- Конфигурация из переменных окружения ---
AI_PROVIDER_URL = os.getenv("AI_PROVIDER_URL", "https://api.deepseek.com/chat/completions")
AI_API_KEY = os.getenv("AI_API_KEY", "").strip()
DEFAULT_MODEL = os.getenv("AI_MODEL", "deepseek-flash").strip()  # deepseek-flash — мультимодальная (текст + изображения)
ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "").strip()

MAX_BODY_BYTES = int(os.getenv("MAX_BODY_BYTES", str(8 * 1024 * 1024)))  # 8 MB (планировки как data URL)
MAX_RPM = int(os.getenv("MAX_RPM", "12"))  # запросов в минуту на ключ/IP
DEFAULT_DAILY_QUOTA = int(os.getenv("DEFAULT_DAILY_QUOTA", "100"))  # запросов в сутки на ключ
MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "8192"))

FORCE_JSON_MODE = os.getenv("FORCE_JSON_MODE", "0").strip() == "1"  # "1" = просить провайдера отвечать строго JSON

ALLOWED_ORIGINS = [
    o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS if ALLOWED_ORIGINS != ["*"] else ["*"],
    allow_credentials=False,
    allow_methods=["POST", "GET", "OPTIONS"],
    allow_headers=["Content-Type", "X-License-Key", "X-Admin-Token"],
)

# Хранилище ключей и счётчиков в памяти (для продакшена на нескольких воркерах замените на Redis/SQLite)
# Формат ключа: key -> {"active": bool, "daily_limit": int, "used_today": int, "day_key": str, "note": str}
KEYS_DB: Dict[str, Dict[str, Any]] = {}

# Предзагрузка стартовых ключей из ENV (через запятую): INITIAL_KEYS="RP-TEST-1111,RP-VIP-2222"
for raw in os.getenv("INITIAL_KEYS", "").split(","):
    k = raw.strip()
    if k:
        KEYS_DB[k] = {
            "active": True,
            "daily_limit": DEFAULT_DAILY_QUOTA,
            "used_today": 0,
            "day_key": time.strftime("%Y-%m-%d"),
            "note": "env_seed",
        }

# Rate limit окна по минутам: bucket -> deque[timestamps]
MINUTE_BUCKETS: Dict[str, deque] = defaultdict(deque)


def _today() -> str:
    return time.strftime("%Y-%m-%d")


def _check_minute_limit(bucket: str, limit: int = MAX_RPM) -> None:
    now = time.monotonic()
    q = MINUTE_BUCKETS[bucket]
    while q and now - q[0] > 60.0:
        q.popleft()
    if len(q) >= limit:
        raise HTTPException(status_code=429, detail="Слишком много запросов. Повторите через минуту.")
    q.append(now)


def _validate_and_consume_license(license_key: str) -> Dict[str, Any]:
    key = (license_key or "").strip()
    if not key or key not in KEYS_DB:
        raise HTTPException(status_code=401, detail="Неверный ключ доступа.")

    entry = KEYS_DB[key]
    if not entry.get("active", True):
        raise HTTPException(status_code=403, detail="Ключ доступа отключён.")

    today = _today()
    if entry.get("day_key") != today:
        entry["day_key"] = today
        entry["used_today"] = 0

    limit = int(entry.get("daily_limit", DEFAULT_DAILY_QUOTA))
    if entry["used_today"] >= limit:
        raise HTTPException(status_code=429, detail="Исчерпан суточный лимит запросов по ключу.")

    entry["used_today"] += 1
    return entry


def _require_admin(x_admin_token: Optional[str]) -> None:
    if not ADMIN_TOKEN or not x_admin_token or not secrets.compare_digest(x_admin_token.strip(), ADMIN_TOKEN):
        raise HTTPException(status_code=403, detail="Доступ запрещён.")


class ChatMessage(BaseModel):
    role: str
    content: Any


class AiRequest(BaseModel):
    model: Optional[str] = None
    messages: List[ChatMessage] = Field(..., min_length=1, max_length=24)
    temperature: float = Field(default=0.2, ge=0.0, le=1.0)
    response_format: Optional[Dict[str, Any]] = None


class IssueKeyRequest(BaseModel):
    daily_limit: int = Field(default=DEFAULT_DAILY_QUOTA, ge=1, le=10000)
    note: str = Field(default="", max_length=120)
    custom_key: Optional[str] = Field(default=None, min_length=6, max_length=64)


class ToggleKeyRequest(BaseModel):
    key: str
    active: bool


@app.get("/health")
async def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/v1/ai")
async def ai_proxy(
    request: Request,
    payload: AiRequest,
    x_license_key: Optional[str] = Header(default=None, alias="X-License-Key"),
) -> Dict[str, Any]:
    if not AI_API_KEY:
        raise HTTPException(status_code=500, detail="Сервер не настроен: отсутствует AI_API_KEY.")

    content_length = request.headers.get("content-length")
    if content_length and int(content_length) > MAX_BODY_BYTES:
        raise HTTPException(status_code=413, detail="Размер запроса превышает допустимый лимит.")

    client_ip = request.client.host if request.client else "unknown"
    _check_minute_limit(f"ip:{client_ip}", limit=MAX_RPM * 2)

    license_entry = _validate_and_consume_license(x_license_key or "")
    _check_minute_limit(f"key:{x_license_key}", limit=MAX_RPM)

    upstream_body = {
        "model": DEFAULT_MODEL,
        "messages": [m.model_dump() for m in payload.messages],
        "temperature": payload.temperature,
        "max_tokens": MAX_OUTPUT_TOKENS,
    }
    if FORCE_JSON_MODE or payload.response_format:
        upstream_body["response_format"] = payload.response_format or {"type": "json_object"}

    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(
                AI_PROVIDER_URL,
                headers={
                    "Authorization": f"Bearer {AI_API_KEY}",
                    "Content-Type": "application/json",
                },
                json=upstream_body,
            )
    except httpx.HTTPError:
        raise HTTPException(status_code=502, detail="Ошибка связи с провайдером ИИ.")

    if resp.status_code >= 400:
        raise HTTPException(status_code=502, detail=f"Провайдер ИИ вернул ошибку {resp.status_code}.")

    data = resp.json()
    data["license_remaining_today"] = max(
        0, int(license_entry["daily_limit"]) - int(license_entry["used_today"])
    )
    return data


# --- Закрытые эндпоинты управления ключами покупателей (только по X-Admin-Token) ---

@app.post("/admin/keys/issue")
async def issue_key(
    body: IssueKeyRequest,
    x_admin_token: Optional[str] = Header(default=None, alias="X-Admin-Token"),
) -> Dict[str, Any]:
    _require_admin(x_admin_token)
    new_key = (
        body.custom_key.strip()
        if body.custom_key
        else f"RP-{secrets.token_hex(2).upper()}-{secrets.token_hex(2).upper()}-{secrets.token_hex(2).upper()}"
    )
    KEYS_DB[new_key] = {
        "active": True,
        "daily_limit": body.daily_limit,
        "used_today": 0,
        "day_key": _today(),
        "note": body.note,
    }
    return {"key": new_key, **KEYS_DB[new_key]}


@app.post("/admin/keys/toggle")
async def toggle_key(
    body: ToggleKeyRequest,
    x_admin_token: Optional[str] = Header(default=None, alias="X-Admin-Token"),
) -> Dict[str, Any]:
    _require_admin(x_admin_token)
    k = body.key.strip()
    if k not in KEYS_DB:
        raise HTTPException(status_code=404, detail="Ключ не найден.")
    KEYS_DB[k]["active"] = body.active
    return {"key": k, **KEYS_DB[k]}


@app.get("/admin/keys")
async def list_keys(
    x_admin_token: Optional[str] = Header(default=None, alias="X-Admin-Token"),
) -> Dict[str, Any]:
    _require_admin(x_admin_token)
    today = _today()
    items = []
    for k, v in KEYS_DB.items():
        used = v["used_today"] if v.get("day_key") == today else 0
        items.append({
            "key": k,
            "active": v.get("active", True),
            "daily_limit": v.get("daily_limit", DEFAULT_DAILY_QUOTA),
            "used_today": used,
            "note": v.get("note", ""),
        })
    return {"count": len(items), "keys": items}
