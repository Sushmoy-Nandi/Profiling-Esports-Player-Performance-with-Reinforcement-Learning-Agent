"""Read-only pilot views. The game invitation is never a research credential."""
import json
from math import hypot, sqrt
import os
from pathlib import Path
import secrets
from statistics import mean, variance
from typing import Literal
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


# Provisional design targets. Freeze these before recruitment. Never auto-switch the study UI.
MIN_PER_ARM = 200
MIN_GAIN_PP = 5
LIMITS = {
    "baseline": ("Baseline hit (%)", 5), "bias": ("Signed offset (ms)", 5),
    "spread": ("Offset SD (ms)", 5), "wrong": ("Wrong lane (%)", 3),
    "omissions": ("Omitted (%)", 3), "invalid": ("Invalid frames (%)", 2),
    "break_seconds": ("Mean break (s)", 10), "retest": ("Retest change (pp)", 5),
    "preview": ("Preview gain (pp)", 5), "wide": ("Window gain (pp)", 5),
}


def completion_interval(values):
    # Wilson limits for Newcombe's independent proportion difference, including 0% and 100%.
    n, p, z = len(values), mean(values)/100, 1.96
    center = (p + z*z/(2*n))/(1 + z*z/n)
    half = z*sqrt(p*(1-p)/n + z*z/(4*n*n))/(1 + z*z/n)
    return 100*(p-center+half), 100*(center+half-p)


def compare(groups, key, label, limit):
    samples = [[r[key] for r in group if r.get(key) is not None] for group in groups]
    means = [mean(x) if x else None for x in samples]
    n = [len(x) for x in samples]
    delta = low = high = None
    passed = False
    if min(n):
        delta = means[1]-means[0]
        if key == "completion":
            (al, ah), (bl, bh) = map(completion_interval, samples)
            low, high = delta-hypot(ah, bl), delta+hypot(al, bh)
            passed = low >= limit
        elif min(n) >= 30:
            half = 1.96*sqrt(sum(variance(x)/len(x) for x in samples))
            low, high = delta-half, delta+half
            passed = low >= -limit and high <= limit
    return dict(label=label, means=means, n=n, delta=delta, low=low, high=high, limit=limit,
                passed=passed and min(n) >= MIN_PER_ARM)


def ui_summary(rows, frame="all"):
    groups = [[r for r in rows if r["ui_arm"] == arm] for arm in ("control", "journey")]
    counts, feedback = [], []
    for group in groups:
        starters = [r for r in group if r["stage"] is not None]
        for r in starters:
            r["completion"] = 100 * (r["stage"] == 4)
        counts.append([len(group), len(starters),
                       *(sum(r["stage"] >= i for r in starters) for i in range(1, 5)),
                       sum(bool(r["confirmed"]) for r in starters)])
        answers = []
        for state in ("finished", "stopped"):
            ratings = [r[state+"_rating"] for r in group if r[state+"_rating"]]
            rounds = [r[state+"_round"] for r in group]
            answers.append(dict(n=len(ratings), rating=mean(ratings) if ratings else None,
                                rounds=[rounds.count(i) for i in range(1, 5)]))
        feedback.append(answers)
    quality = []
    for group in groups:
        saved = [r for r in group if r["hits"] and
                 (frame == "all" or (r["frame_ms"] < 14) == (frame == "fast"))]
        for r in saved:
            r["baseline"] = r["hits"]["standard"]
            for k in ("retest", "preview", "wide"):
                r[k] = r["hits"][k]-r["baseline"]
        quality.append(saved)
    metrics = [compare(groups, "completion", "Completion (%)", MIN_GAIN_PP)]
    metrics.extend(compare(quality, key, *spec) for key, spec in LIMITS.items())
    return dict(counts=counts, feedback=feedback, metrics=metrics, minimum=MIN_PER_ARM)


@router.get("/ui-pilot", dependencies=[Depends(require_access)])
def ui_pilot(order: Literal["all", "A", "B"] = "all", frame: Literal["all", "fast", "standard"] = "all"):
    with reader() as db:
        rows = db.execute("SELECT * FROM public.pilot_ui_sample WHERE %s='all' OR block_order=%s",
                          (order, order)).fetchall()
    return ui_summary(rows, frame)


@router.get("/showcase")
def showcase(deadline: int = Depends(require_access)):
    with reader() as db:
        rows = db.execute("""SELECT round_id, created_at, mode, consent, summary
            FROM public.showcase_dashboard ORDER BY created_at DESC, round_id""").fetchall()
    return {"rounds": rows, "seconds_left": max(0, int(deadline-time()))}


@router.get("/showcase/{round_id}", dependencies=[Depends(require_access)])
def showcase_detail(round_id: UUID):
    with reader() as db:
        row = db.execute("SELECT notes FROM public.showcase_dashboard WHERE round_id=%s",
                         (round_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "Round no longer available.")
    return row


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
