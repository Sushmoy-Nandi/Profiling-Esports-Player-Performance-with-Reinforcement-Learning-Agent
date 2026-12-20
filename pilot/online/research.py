"""Read-only pilot views. The game invitation is never a research credential."""
import json
import os
from pathlib import Path
import secrets
import tomllib
from time import time
from uuid import UUID

import certifi
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import HTMLResponse
from itsdangerous import BadData, URLSafeTimedSerializer
import psycopg
from psycopg.rows import dict_row
from pydantic import BaseModel, SecretStr

root = Path(__file__).parent
config = tomllib.loads((root / "rl.toml").read_text(encoding="utf-8"))
policy = config["promotion"]
router = APIRouter(prefix="/research")
COOKIE = "__Host-pilot-research"
TTL = 1800


class Login(BaseModel):
    password: SecretStr


def password():
    value = os.getenv("RESEARCH_PASSWORD", "").strip()
    if len(value) < 24 or not os.getenv("RESEARCH_DATABASE_URL", "").strip():
        raise HTTPException(503, "Research access is unavailable.")
    return value


def signer():
    return URLSafeTimedSerializer(password(), salt="pilot-research-v1")


def expires(request: Request):
    try:
        claim, issued = signer().loads(request.cookies.get(COOKIE, ""), max_age=TTL, return_timestamp=True)
        if claim == "research":
            return int(issued.timestamp()) + TTL
    except BadData:
        pass
    return 0


def require_access(request: Request):
    deadline = expires(request)
    if deadline <= time():
        raise HTTPException(401, "Sign in to continue.")
    return deadline


def reader():
    return psycopg.connect(os.environ["RESEARCH_DATABASE_URL"].strip(), connect_timeout=8,
                           sslmode="verify-full", sslrootcert=certifi.where(),
                           prepare_threshold=None, row_factory=dict_row)


@router.get("", response_class=HTMLResponse)
def page(request: Request):
    name = "research.html" if expires(request) > time() else "login.html"
    return (root / name).read_text(encoding="utf-8")


@router.post("/login", status_code=204)
def login(data: Login, response: Response):
    if not secrets.compare_digest(data.password.get_secret_value().encode(), password().encode()):
        raise HTTPException(401, "Incorrect password.")
    response.set_cookie(COOKIE, signer().dumps("research"), max_age=TTL,
                        secure=True, httponly=True, samesite="strict", path="/")


@router.post("/logout", status_code=204)
def logout(response: Response):
    response.delete_cookie(COOKIE, secure=True, httponly=True, samesite="strict", path="/")


@router.get("/sessions")
def sessions(deadline: int = Depends(require_access)):
    with reader() as db:
        rows = db.execute("SELECT * FROM public.pilot_dashboard ORDER BY created_at DESC, receipt").fetchall()
        pending = db.execute("SELECT * FROM public.pilot_progress").fetchall()
        monitor = db.execute("SELECT * FROM public.pilot_monitor").fetchone()
        monitor.update(auto_promote=os.getenv("AUTO_PROMOTE") == "true",
                       minimum=config["adaptation"]["minimum_participants"],
                       evaluation=max(policy["minimum_evaluation"],policy["powered_minimum"]),
                       per_order=policy["minimum_per_order"])
        counts = db.execute("""SELECT reason, sum(total)::bigint AS total FROM public.pilot_counts
                               WHERE day > current_date-90 GROUP BY reason ORDER BY reason""").fetchall()
    return {"sessions": rows, "monitor": monitor, "rejections": counts, "pending": pending,
            "synthetic": json.loads((root / "benchmark.json").read_text()),
            "seconds_left": max(0, int(deadline - time()))}


@router.get("/sessions/{receipt}", dependencies=[Depends(require_access)])
def gameplay(receipt: UUID):
    with reader() as db:
        row = db.execute("""SELECT s.session_data FROM public.pilot_sessions s
                            JOIN public.pilot_dashboard d USING(receipt) WHERE d.receipt=%s""",
                         (receipt,)).fetchone()
    if row is None:
        raise HTTPException(404, "Session no longer available.")
    return row["session_data"]
