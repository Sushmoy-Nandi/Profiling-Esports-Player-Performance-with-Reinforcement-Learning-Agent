"""Personal and common study invitations with a separately authenticated dashboard."""
import os
import math
import hashlib
import json
import re
import secrets
import statistics
import tomllib
from pathlib import Path
from typing import Annotated, Literal

import certifi
import numpy as np
import psycopg
from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.exceptions import RequestValidationError
from psycopg.types.json import Jsonb
from pydantic import BaseModel, ConfigDict, Field, UUID4

from esports_profiling.rl.pilot_report import estimate, load_weights, score_session
from esports_profiling.rl.telemetry import events, timing
from esports_profiling.rl.adapt import verify_version
from retrain import scheduled, training_connection
from research import router, require_access

root = Path(__file__).parent
model = load_weights(root / "weights.npz")
short_model = json.loads((root / "showcase_model.json").read_text())
short_model["state"] = {k: short_model.pop(k) for k in list(short_model) if "." in k}
showcase_policy = json.loads((root / "showcase_policy.json").read_text(encoding="utf-8"))
config = tomllib.loads((root / "rl.toml").read_text())
conditions = config["pilot"]["conditions"]
collection = config["collection"]
model_hash = hashlib.sha256((root / "weights.npz").read_bytes()).hexdigest()
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.include_router(router)
Time = Annotated[float, Field(ge=0, le=1e10)]
Lane = Literal["left", "right"]
JOIN_COOKIE = "__Host-journey"


class Record(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)


class Trial(Record):
    block: Literal["practice", "standard", "preview", "wide", "retest"]
    note: int = Field(ge=1, le=100)
    target: Lane
    displayed_lane: Lane
    key: Lane | None
    key_ms: Time | None
    onset_ms: Time
    cue_ms: Time
    beat_ms: Time
    max_frame_ms: Time
    preview_ms: Literal[120, 300]
    window_ms: Literal[50, 75]
    valid: bool


class Session(Record):
    order: Literal["A", "B"]
    frame_ms: float = Field(gt=0, le=20)
    frame_limit_ms: float = Field(ge=25, le=40)
    trials: list[Trial] = Field(max_length=1000)


class Submission(Record):
    receipt: UUID4 = Field(strict=False)
    consent: Literal["timing-v1", "timing-v2"]
    study_agreed: bool = False
    training_opt_in: bool = False
    notice_language: Literal["en", "bn"] | None = None
    ui_consent: Literal["ui-v1"] | None = None
    progress_consent: Literal["progress-v1"] | None = None
    session: Session


class Invitation(Record):
    device_check: bool
    review_confirmed: bool
    ui_pilot: bool = False


class ReviewChecks(Record):
    protocol: bool
    consent: bool
    storage: bool
    decision: bool


class Enrollment(Record):
    action: Literal["status", "open", "pause", "rotate", "save_review"]
    checks: ReviewChecks | None = None
    review_confirmed: bool = False
    capacity: int = Field(default=150, ge=1, le=10000)


class Join(Record):
    code: str = Field(max_length=36)
    study_agreed: bool
    consent: Literal["timing-v2"]


class Progress(Record):
    permission: Literal["progress-v1"]
    completed: int = Field(ge=0, le=4)


class Feedback(Record):
    permission: Literal["feedback-v1"]
    outcome: Literal["finished", "stopped"]
    rating: int | None = Field(default=None, ge=1, le=5)
    longest: int | None = Field(default=None, ge=1, le=4)


def authorize(header, name):
    secret = os.getenv(name, "").strip()
    if not secret or not os.getenv("DATABASE_URL", "").strip():
        raise HTTPException(503, "Collection is offline.")
    if not secrets.compare_digest(header.encode(), f"Bearer {secret}".encode()):
        raise HTTPException(403, "Use the full invitation link.")


def personal_hash(authorization, request=None):
    if authorization == "Journey" and request is not None:
        secret = request.cookies.get(JOIN_COOKIE, "")
        if re.fullmatch(r"[A-Za-z0-9_-]{43}", secret):
            return hashlib.sha256(("common:" + secret).encode()).hexdigest()
        return None
    if re.fullmatch(r"Bearer p2_[A-Za-z0-9_-]{32}", authorization):
        return hashlib.sha256(authorization[7:].encode()).hexdigest()
    return None


def invited(request: Request, authorization: str = Header("")):
    digest = personal_hash(authorization, request)
    if digest is None:
        authorize(authorization, "PILOT_INVITE")
        return None, None, False, "control", False
    with connect() as db:
        row = db.execute("SELECT * FROM public.pilot_entry(%s)", (digest,)).fetchone()
    if row is None:
        raise HTTPException(403, "Invalid or expired invitation.")
    return digest, *row


def connect():
    return psycopg.connect(os.environ["DATABASE_URL"].strip(), connect_timeout=8,
                           sslmode="verify-full", sslrootcert=certifi.where(), prepare_threshold=None)


@app.exception_handler(psycopg.Error)
async def unavailable(request, exc):
    reason = next((s for s in ("certificate verify failed", "authentication failed", "timeout",
                               "permission denied", "could not translate host") if s in str(exc)), "other")
    print("Database failure", type(exc).__name__, exc.sqlstate, reason)
    return JSONResponse({"detail": "Storage unavailable. Retry shortly."}, status_code=503)


@app.exception_handler(RequestValidationError)
async def invalid(request, exc):
    return JSONResponse({"detail": "Invalid or incomplete session."}, status_code=422)


@app.middleware("http")
async def private(request: Request, call_next):
    if request.method == "POST" and len(await request.body()) > 400_000:
        return JSONResponse({"detail": "Session too large."}, status_code=413)
    response = await call_next(request)
    response.headers.update({"Cache-Control": "no-store", "X-Frame-Options": "DENY",
                             "Referrer-Policy": "no-referrer", "X-Content-Type-Options": "nosniff"})
    if request.url.path.startswith("/research"):
        response.headers["X-Robots-Tag"] = "noindex, nofollow"
        response.headers["Content-Security-Policy"] = ("default-src 'none'; style-src 'unsafe-inline'; "
                                                       "script-src 'unsafe-inline'; connect-src 'self'; "
                                                       "frame-ancestors 'none'; form-action 'self'; base-uri 'none'")
    return response


@app.get("/join", response_class=HTMLResponse)
@app.get("/", response_class=HTMLResponse)
def game():
    return (root / "index.html").read_text(encoding="utf-8")


@app.get("/research-information", response_class=HTMLResponse)
@app.get("/consent", response_class=HTMLResponse)
@app.get("/privacy", response_class=HTMLResponse)
def study_document(request: Request):
    route = request.scope["route"].path.lstrip("/")
    return (root / f"{route}.html").read_text(encoding="utf-8")


@app.get("/arcade", response_class=HTMLResponse)
def arcade():
    return (root / "arcade.html").read_text(encoding="utf-8")


@app.get("/showcase", response_class=HTMLResponse)
@app.get("/penalty", response_class=HTMLResponse)
def showcase(request: Request):
    route = request.scope["route"].path.lstrip("/")
    return HTMLResponse((root / f"{route}.html").read_text(encoding="utf-8"), headers={
        "Content-Security-Policy": "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                                   "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    })


class ShowcaseNote(Record):
    target: Literal[-1, 1]
    key: Literal[-1, 0, 1]
    offset: Annotated[float, Field(ge=-300, lt=200)] | None
    ai_key: Literal[-1, 0, 1] | None
    ai_offset: Annotated[float, Field(ge=-300, le=3000)] | None


class ShowcaseReceipt(Record):
    receipt: UUID4 = Field(strict=False)

    def digest(self):
        return hashlib.sha256(self.receipt.bytes).hexdigest()


class SharedShowcase(ShowcaseReceipt):
    consent: Literal["showcase-v1"]
    game: Literal["rhythm", "penalty"] = "rhythm"


class ShowcaseRound(SharedShowcase):
    mode: Literal["quick", "duel"]
    notes: list[ShowcaseNote] = Field(min_length=20, max_length=20)


class WatchNote(Record):
    target: Literal[-1, 1]
    ai_offset: Annotated[float, Field(ge=-300, le=3000)] | None
    votes: list[Annotated[int, Field(ge=-18, le=18)]] = Field(min_length=1, max_length=18)


class WatchRound(SharedShowcase):
    mode: Literal["watch"]
    notes: list[WatchNote] = Field(min_length=20, max_length=20)


def watch_attempt(note: WatchNote):
    trace, previous = [], 0
    for t, evidence in zip(range(300, -50, -20), note.votes):
        if abs(evidence - previous) != 1 or (trace and trace[-1]["choice"] != 0):
            raise HTTPException(422, "Invalid AI cue sequence.")
        values = showcase_policy.get(f"{t},{evidence}", [0, 0, 0])
        trace.append(dict(t=t, evidence=evidence, q=values, choice=values.index(max(values))))
        previous = evidence
    choice = trace[-1]["choice"]
    if choice:
        if note.ai_offset is None or note.ai_offset + trace[-1]["t"] <= 0:
            raise HTTPException(422, "Invalid AI response time.")
    elif len(trace) != 18 or note.ai_offset is not None:
        raise HTTPException(422, "Incomplete AI attempt.")
    key = (0, -1, 1)[choice]
    reward = int(key == note.target and abs(note.ai_offset) <= 50)
    return dict(target=note.target, ai_key=key, ai_offset=note.ai_offset, trace=trace, reward=reward)


def showcase_summary(game):
    for n in game.notes:
        if ((n.key == 0) != (n.offset is None) or (game.mode == "duel") != (n.ai_key is not None)
                or bool(n.ai_key) != (n.ai_offset is not None)):
            raise HTTPException(422, "Invalid showcase tap.")
    taps = [n for n in game.notes if n.key]
    right = [n for n in taps if n.key == n.target]
    result = dict(game=game.game, hits=sum(abs(n.offset) <= 50 for n in right),
                  early=sum(n.offset < -50 for n in right), late=sum(n.offset > 50 for n in right),
                  wrong=len(taps)-len(right), omitted=20-len(taps), ai_hits=None,
                  cue=None, motor=None, status="Too few taps", model="showcase-20-v1")
    if game.mode == "duel":
        result["ai_hits"] = sum(n.ai_key == n.target and abs(n.ai_offset) <= 50 for n in game.notes)
    if len(taps) >= 12:
        offsets = np.array([[n.offset for n in game.notes]], dtype=float)
        wrong = np.array([[n.key != n.target for n in game.notes]])
        features = np.column_stack((events(offsets, wrong), timing(offsets)))
        cue, motor = estimate(features, short_model)[0]
        if 55 <= cue <= 95 and 10 <= motor <= 60:
            result.update(cue=float(cue), motor=float(motor), status="Estimated")
        else:
            result["status"] = "Outside range"
    return result


@app.post("/api/showcase")
def save_showcase(game: ShowcaseRound | WatchRound, request: Request):
    if request.headers.get("X-Showcase") != "share":
        raise HTTPException(403, "Use the showcase sharing control.")
    if isinstance(game, WatchRound):
        notes = [watch_attempt(note) for note in game.notes]
        result = dict(game=game.game, ai_hits=sum(note["reward"] for note in notes),
                      status="AI only", model="showcase-q-a7-v1")
    else:
        notes = [note.model_dump() for note in game.notes]
        result = showcase_summary(game)
    try:
        with connect() as db:
            receipt = db.execute("SELECT public.save_showcase(%s,%s,%s,%s,%s)",
                (game.digest(), game.consent, game.mode, Jsonb(notes), Jsonb(result))).fetchone()[0]
    except psycopg.Error as exc:
        if exc.sqlstate == "P0527":
            raise HTTPException(429, "Showcase full for today.") from exc
        raise
    if receipt is None:
        raise HTTPException(409, "Receipt already used.")
    return {"round_id": receipt}


@app.post("/api/showcase/remove", status_code=204)
def remove_showcase(data: ShowcaseReceipt, request: Request):
    if request.headers.get("X-Showcase") != "remove":
        raise HTTPException(403, "Use the showcase removal control.")
    with connect() as db:
        db.execute("SELECT public.remove_showcase(%s)", (data.digest(),))


@app.post("/research/enrollment", dependencies=[Depends(require_access)])
def enrollment(data: Enrollment, request: Request):
    if request.headers.get("x-pilot-action") != "enrollment":
        raise HTTPException(403, "Use the research dashboard.")
    if data.action == "open" and not data.review_confirmed:
        raise HTTPException(422, "Confirm the study and model consent review first.")
    if (data.action == "save_review") != (data.checks is not None):
        raise HTTPException(422, "Save the checklist separately.")
    with connect() as db:
        draft = Jsonb(data.checks.model_dump()) if data.checks else None
        checks, updated = db.execute("SELECT * FROM public.pilot_ethics(%s)", (draft,)).fetchone()
        if data.action == "open" and checks != dict.fromkeys(ReviewChecks.model_fields, True):
            raise HTTPException(422, "Complete and save the common link review first.")
        code, enabled, capacity, count, reviewed = db.execute(
            "SELECT * FROM public.pilot_manage_join(%s,%s,%s)",
            ("status" if data.checks else data.action, data.review_confirmed, data.capacity)).fetchone()
    return dict(path=f"/join#code={code}", enabled=enabled, capacity=capacity,
                registrations=count, reviewed_at=reviewed, checks=checks, checks_updated_at=updated)


@app.post("/api/join")
def join(data: Join, request: Request, response: Response, authorization: str = Header("")):
    if authorization != "Journey":
        raise HTTPException(403, "Use the common study page.")
    digest = personal_hash(authorization, request)
    with connect() as db:
        state = db.execute("SELECT public.pilot_join(%s,%s,%s)",
                           (data.code, digest, data.study_agreed)).fetchone()[0]
    if state == "open" and data.study_agreed and not digest:
        # Verify cookie storage before reserving a slot. Retrying a lost response reuses this key.
        response.set_cookie(JOIN_COOKIE, secrets.token_urlsafe(32), secure=True, httponly=True,
                            samesite="strict", max_age=90*86400, path="/")
        return {"state": "check_cookie"}
    if state == "expired":
        response.delete_cookie(JOIN_COOKIE, secure=True, httponly=True, samesite="strict", path="/")
    return {"state": state}


@app.post("/research/invitations", dependencies=[Depends(require_access)])
def issue(data: Invitation, request: Request):
    if request.headers.get("x-pilot-action") != "invite":
        raise HTTPException(403, "Use the research dashboard.")
    if data.device_check and data.ui_pilot:
        raise HTTPException(422, "Choose one invitation type.")
    if not data.device_check and not data.review_confirmed:
        raise HTTPException(422, "Confirm study review before issuing participant invitations.")
    token = "p2_" + secrets.token_urlsafe(24)
    digest = personal_hash("Bearer " + token)
    with connect() as db:
        if data.ui_pilot:
            row = db.execute("SELECT * FROM public.pilot_assign_ui(%s)", (digest,)).fetchone()
            if not row:
                raise HTTPException(409, "Wait until the current validation round closes.")
            return {"token": token, "order": row[0], "group": "UI pilot", "ui_version": row[1]}
        order, cohort = db.execute("SELECT * FROM public.pilot_assign(%s,%s)",
                                   (digest, data.device_check)).fetchone()
        entry = db.execute("SELECT * FROM public.pilot_entry(%s)", (digest,)).fetchone()
        if entry != (order, not data.device_check, "journey", False):
            raise HTTPException(503, "Journey invitation setup is incomplete.")
    return {"token": token, "order": order, "group": cohort, "ui_version": entry[2]}


@app.post("/api/withdraw")
def withdraw(request: Request, authorization: str = Header("")):
    digest = personal_hash(authorization, request)
    if not digest:
        raise HTTPException(403, "Use your personal study invitation.")
    with connect() as db:
        db.execute("SELECT pg_advisory_xact_lock(230511)")
        if not db.execute("SELECT public.pilot_withdraw(%s)", (digest,)).fetchone()[0]:
            raise HTTPException(403, "Unknown invitation.")
    return {"withdrawn": True}


@app.post("/api/withdraw-study")
def withdraw_study(request: Request, response: Response, authorization: str = Header("")):
    digest = personal_hash(authorization, request)
    if not digest:
        raise HTTPException(403, "Use your personal study invitation.")
    with connect() as db:
        if not db.execute("SELECT public.pilot_delete_study(%s)", (digest,)).fetchone()[0]:
            raise HTTPException(403, "Unknown invitation.")
    if authorization == "Journey":
        response.delete_cookie(JOIN_COOKIE, secure=True, httponly=True, samesite="strict", path="/")
    return {"deleted": True}


@app.get("/api/ready")
def ready(invitation=Depends(invited)):
    _, order, allowed, ui, pilot = invitation
    with connect() as db:
        available = db.execute("""select has_function_privilege(
            'public.pilot_monitored_submit(text,uuid,text,boolean,text,jsonb,jsonb,bigint,numeric[])','EXECUTE')""").fetchone()[0]
    if not available:
        raise HTTPException(503, "Collection unavailable.")
    return {"ready": True, "order": order, "can_opt_in": allowed, "ui_version": ui, "ui_pilot": pilot}


@app.post("/api/ui-response", status_code=204)
def ui_response(data: Progress | Feedback, authorization: str = Header("")):
    digest = personal_hash(authorization)
    if not digest:
        raise HTTPException(403, "Use your UI pilot invitation.")
    if isinstance(data, Progress):
        values = (data.completed, None, None, None)
    else:
        if data.rating is None and data.longest is None:
            raise HTTPException(422, "Choose at least one answer.")
        values = (None, data.outcome, data.rating, data.longest)
    with connect() as db:
        if not db.execute("SELECT public.pilot_ui_response(%s,%s,%s,%s,%s,%s)",
                          (digest, data.permission, *values)).fetchone()[0]:
            raise HTTPException(403, "Invalid or expired UI pilot invitation.")


def reject(reason, detail):
    with connect() as db:
        db.execute("SELECT public.pilot_count(%s)", (reason,))
    raise HTTPException(422, detail)


def validate_trials(session):
    """Verify practice, failed frame retries and all scored notes on the server."""
    limit = max(25, 2 * session["frame_ms"])
    if session["frame_limit_ms"] != limit:
        raise ValueError("Invalid frame limit.")
    middle = ["preview", "wide"] if session["order"] == "A" else ["wide", "preview"]
    blocks = ["practice"] * 6 + [b for b in ["standard", *middle, "retest"] for _ in range(100)]
    count = 0
    last = -1
    log = []
    taps = []
    for row in session["trials"]:
        block = row["block"]
        number = count+1 if count < 6 else (count-6) % 100+1
        preview, window = conditions.get(block, conditions["standard"])
        if (count >= len(blocks) or blocks[count] != block or row["note"] != number
                or (row["preview_ms"], row["window_ms"]) != (preview, window)):
            raise ValueError("Invalid block order or note sequence.")
        onset, cue, beat = row["onset_ms"], row["cue_ms"], row["beat_ms"]
        key, pressed = row["key"], row["key_ms"]
        gap = row["max_frame_ms"]
        if (onset <= last or not onset < cue <= beat or gap <= 0
                or row["target"] != row["displayed_lane"] or (key is None) != (pressed is None)
                or (pressed is not None and not cue <= pressed <= beat+250)):
            raise ValueError("Invalid note timing, cue or key.")
        last = beat + 299
        valid = gap <= limit and abs(beat-cue-preview) <= limit
        if row["valid"] != valid or (valid and not 899 <= beat-onset <= 901+limit):
            raise ValueError("Invalid frame timing.")
        if not valid:
            continue
        count += 1
        if block != "practice":
            offset = None if pressed is None else round((pressed-beat)*1000)
            log.append((block, row["target"], key, offset))
            if block == "standard" and offset is not None:
                taps.append(offset/1000)
    if count != len(blocks):
        raise ValueError("Incomplete session.")
    return taps, hashlib.sha256(json.dumps(log).encode()).hexdigest()


def serve(session, snapshot, opted):
    epoch, active, candidate, previous, prior = snapshot
    v1 = collection["served_model_id"]
    bad = []

    def predict(version, artifact):
        if version == v1:
            report = score_session(session, conditions, model)
            report.update(served_model_id=v1, fallback_reason=None)
            return report
        try:
            verify_version(artifact, version, collection, model_hash)
            report = score_session(session, conditions, model, candidate=artifact, base_model_hash=model_hash)
            for gain in report["gains_pp"].values():
                hit = report["hit_pct"]["standard"] + gain["predicted"]
                if not math.isfinite(hit) or (report["served_model_id"] != v1 and not -1e-8 <= hit <= 100+1e-8):
                    raise ValueError("Invalid hit forecast.")
            return report
        except (ValueError, KeyError, TypeError, IndexError, ArithmeticError):
            bad.append(version)
            return None

    report = predict(active, candidate)
    reference = predict(previous, prior) if previous and (opted or report is None) else None
    shadow = None
    if bad:
        # Only the trainer can retire an incompatible version. Never trust a client-supplied ID.
        with training_connection() as trainer:
            trainer.execute("SELECT public.pilot_fault(%s,%s)", (epoch, bad))
        if report is None:
            report = reference or predict(v1, None)
            report["fallback_reason"] = "invalid_forecast"
    elif reference:
        shadow = [reference["gains_pp"][k]["predicted"] for k in ("preview", "wide")]
    return report, shadow


@app.post("/api/session")
def submit(data: Submission, invitation=Depends(invited)):
    digest, order, allowed, ui, pilot = invitation
    if pilot != bool(data.ui_consent) or (data.progress_consent and not pilot):
        raise HTTPException(422, "Check your UI pilot consent.")
    if data.consent == "timing-v2":
        if not data.study_agreed or (data.training_opt_in and (not allowed or pilot or ui != "journey")):
            raise HTTPException(422, "Invalid study or training consent.")
    elif digest or data.training_opt_in or data.notice_language:
        raise HTTPException(422, "Use the current study consent.")
    if order and data.session.order != order:
        reject("wrong_order", "Use your assigned block order.")
    session = data.session.model_dump()
    if sum(t["valid"] for t in session["trials"]) != 406:
        reject("incomplete", "Expected six practice and 400 scored notes.")
    try:
        taps, fingerprint = validate_trials(session)
    except ValueError as exc:
        reject("invalid_trials", str(exc))
    if not taps:
        reject("no_baseline", "No baseline responses were recorded. Restart the study.")
    with connect() as db:
        snapshot = db.execute("SELECT * FROM public.pilot_serving()").fetchone()
        report, shadow = serve(session, snapshot, data.training_opt_in)
        report["ui_version"] = ui
        if data.notice_language and data.consent == "timing-v2":
            report.update(notice_version=1, notice_language=data.notice_language)
        if pilot:
            report.update(ui_consent=data.ui_consent, progress_consent=data.progress_consent)
            fingerprint = "ui:" + fingerprint
        cue, sd = report["effective_estimates_cue_pct_motor_ms"]["standard"]
        report["baseline_responses"] = len(taps)
        report["outside_training_range"] = not (55 <= cue <= 95 and 10 <= sd <= 60)
        report["unusual_timing"] = abs(statistics.median(taps)) > collection["unusual_median_offset_ms"]
        report["unreliable_frames"] = report["rejected_trials"]/len(session["trials"]) > collection["max_invalid_fraction"]
        report.update(protocol_version=collection["protocol_version"], feature_version=collection["feature_version"],
                      base_model_hash=model_hash)
        state, original = db.execute("SELECT * FROM public.pilot_monitored_submit(%s,%s,%s,%s,%s,%s,%s,%s,%s::numeric[])",
                                     (digest, data.receipt, data.consent, data.training_opt_in,
                                      fingerprint, Jsonb(session), Jsonb(report), snapshot[0], shadow)).fetchone()
    if state == "conflict":
        raise HTTPException(409, "Receipt already used for a different submission.")
    if state == "retry" and original.get("notice_language") != data.notice_language:
        raise HTTPException(409, "Notice language differs from the original submission.")
    if state == "retry" and pilot and original.get("progress_consent") != data.progress_consent:
        raise HTTPException(409, "Progress consent differs from the original submission.")
    if state in ("invalid_invite", "invalid_consent"):
        raise HTTPException(403, "Invitation or consent has changed.")
    return original if state == "retry" else report


@app.get("/api/expire")
def expire(authorization: str = Header("")):
    authorize(authorization, "CRON_SECRET")
    with connect() as db:
        db.execute("SELECT pg_advisory_xact_lock(230511)")
        db.execute("select public.expire_timing_sessions()")
        db.execute("SELECT public.remove_showcase(NULL)")
    return {"ok": True}


@app.get("/api/retrain")
def retrain(authorization: str = Header("")):
    if os.getenv("VERCEL_ENV") != "production":
        raise HTTPException(404, "Unavailable.")
    authorize(authorization, "CRON_SECRET")
    if not os.getenv("TRAINING_DATABASE_URL", "").strip():
        raise HTTPException(503, "Training unavailable.")
    try:
        return scheduled(config)
    except (ValueError, TypeError, KeyError, OSError, ArithmeticError):
        raise HTTPException(503, "Training checks failed.") from None
