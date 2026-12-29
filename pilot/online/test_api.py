"""Run from the repo root after scripts/build_pilot.py."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path("build/online").resolve()))
import main
import research


def example(order="A"):
    middle = ["preview", "wide"] if order == "A" else ["wide", "preview"]
    trials = []
    for block in ["practice", "standard", *middle, "retest"]:
        preview, window = main.conditions.get(block, (120, 50))
        for n in range(6 if block == "practice" else 100):
            start = len(trials) * 1220
            trials.append(dict(block=block, note=n+1, onset_ms=start, cue_ms=start+900-preview,
                               beat_ms=start+900, target="right", displayed_lane="right",
                               preview_ms=preview, window_ms=window, max_frame_ms=17,
                               key="right" if n % 10 else "left", key_ms=start+860+n, valid=True))
    return {"receipt": str(uuid4()), "consent": "timing-v1",
            "session": dict(order=order, frame_ms=16.5, frame_limit_ms=33, trials=trials)}


@patch.dict(os.environ, PILOT_INVITE="test-key", DATABASE_URL="unused", CRON_SECRET="other")
@patch("main.connect")
class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(main.app, headers={"Authorization": "Bearer test-key"})

    def test_showcase_game_routes(self, connect):
        for route, game in (("showcase", "rhythm"), ("penalty", "penalty")):
            response = self.client.get(f"/{route}")
            self.assertEqual(response.status_code, 200)
            self.assertIn(f'data-game="{game}"', response.text)
            self.assertIn("connect-src 'self'", response.headers["Content-Security-Policy"])
        connect.assert_not_called()

    def test_public_study_documents(self, connect):
        for route in ("research-information", "consent", "privacy"):
            response = self.client.get(f"/{route}?lang=bn")
            self.assertEqual(response.status_code, 200)
            self.assertIn('<article lang="bn"><h2>', response.text)
            self.assertIn('<article lang="en"><h2>', response.text)
            self.assertNotIn("@route@", response.text)
            self.assertFalse(response.cookies)
            self.assertEqual(self.client.post("/" + route).status_code, 405)
        connect.assert_not_called()

    def test_arcade_is_local_only(self, connect):
        response = self.client.get("/arcade")
        self.assertEqual(response.status_code, 200)
        self.assertIn("connect-src 'none'", response.text)
        self.assertNotIn("/api/", response.text)
        self.assertEqual(self.client.post("/arcade").status_code, 405)
        self.assertEqual(self.client.post("/api/session", json={"mode": "arcade", "score": 500}).status_code, 422)
        connect.assert_not_called()

    def test_showcase_runs_without_study_access(self, connect):
        response = self.client.get("/showcase")
        self.assertEqual(response.status_code, 200)
        self.assertIn("connect-src 'self'", response.headers["content-security-policy"])
        for token in ("/api/session", "@Q_TABLE@", "@NETWORK@"):
            self.assertNotIn(token, response.text)
        self.assertEqual(self.client.post("/showcase").status_code, 405)
        connect.assert_not_called()

    def test_showcase_requires_consent_and_recomputes(self, connect):
        notes = [dict(target=1, key=1, offset=(i-10)*7, ai_key=None, ai_offset=None) for i in range(20)]
        game = dict(receipt=str(uuid4()), mode="quick", notes=notes)
        send = lambda data: self.client.post("/api/showcase", json=data, headers={"X-Showcase": "share"})
        self.assertEqual(send(game).status_code, 422)
        game["consent"] = "showcase-v1"
        self.assertEqual(self.client.post("/api/showcase", json=game).status_code, 403)
        for patch in (dict(notes=notes[:-1]), dict(consent=False), dict(mode="watch"), dict(hits=20), dict(game="arcade"),
                      dict(mode="duel"), dict(notes=[dict(notes[0], key=0)]+notes[1:])):
            self.assertEqual(send({**game, **patch}).status_code, 422)
        connect.assert_not_called()
        db = connect.return_value.__enter__.return_value
        db.execute.return_value.fetchone.return_value = [uuid4()]
        self.assertEqual(send(game).status_code, 200)
        result = db.execute.call_args.args[1][-1].obj
        self.assertEqual(result["game"], "rhythm")
        self.assertEqual(result["hits"], 15)
        self.assertAlmostEqual(result["cue"], 87.802, places=2)
        self.assertAlmostEqual(result["motor"], 47.498, places=2)
        self.assertEqual(send({**game, "game": "penalty"}).status_code, 200)
        result = db.execute.call_args.args[1][-1].obj
        self.assertEqual(result["game"], "penalty")
        self.assertAlmostEqual(result["cue"], 87.802, places=2)
        for n in notes[:9]:
            n.update(offset=None, key=0)
        self.assertEqual(send(game).status_code, 200)
        self.assertIsNone(db.execute.call_args.args[1][-1].obj["cue"])
        db.execute.return_value.fetchone.return_value = [None]
        self.assertEqual(send(game).status_code, 409)

    def test_watch_scores_the_policy_trace(self, connect):
        votes = [1, 0, 1, 2, 1, 2, 3, 2, 3, 4, 5, 6]
        note = dict(target=1, ai_offset=0, votes=votes)
        game = dict(receipt=str(uuid4()), mode="watch", game="penalty", notes=[note]*20)
        send = lambda data: self.client.post("/api/showcase", json=data, headers={"X-Showcase": "share"})
        self.assertEqual(send(game).status_code, 422)
        game["consent"] = "showcase-v1"
        for attempt in (dict(note, votes=votes[:-1]), dict(note, votes=votes+[7]),
                        dict(note, votes=[-2]), dict(note, ai_offset=None), dict(note, reward=1)):
            self.assertEqual(send({**game, "notes": [attempt]*20}).status_code, 422)
        connect.assert_not_called()
        db = connect.return_value.__enter__.return_value
        db.execute.return_value.fetchone.return_value = [uuid4()]
        self.assertEqual(send(game).status_code, 200)
        _, _, mode, attempts, result = db.execute.call_args.args[1]
        self.assertEqual(mode, "watch")
        self.assertEqual(result.obj["ai_hits"], 20)
        self.assertNotIn("hits", result.obj)
        saved = attempts.obj[0]
        self.assertEqual((saved["reward"], saved["ai_key"]), (1, 1))
        self.assertEqual(saved["trace"][0]["choice"], 0)
        self.assertEqual(saved["trace"][-1]["q"], main.showcase_policy["80,6"])
        self.assertEqual(saved["trace"][-1]["choice"], 2)

    def test_valid(self, connect):
        connect.return_value.__enter__.return_value.execute.return_value.fetchone.side_effect = [(0, "v1-100-timing", None, None, None), ("legacy", None)] * 2
        for order in ("A", "B"):
            response = self.client.post("/api/session", json=example(order))
            self.assertEqual(response.status_code, 200, response.text[:200])
            self.assertEqual(response.json()["order"], order)
            self.assertAlmostEqual(response.json()["gains_pp"]["wide"]["observed"], 9)
            self.assertNotIn("trials", response.json())
        self.assertEqual(connect.return_value.__enter__.return_value.execute.call_count, 4)

    def test_cron_is_production_only(self, connect):
        with patch.dict(os.environ, VERCEL_ENV="preview", TRAINING_DATABASE_URL="mock"), patch("main.scheduled") as job:
            client = TestClient(main.app, headers={"Authorization": "Bearer other"})
            self.assertEqual(client.get("/api/retrain").status_code, 404)
            os.environ["VERCEL_ENV"] = "production"
            self.assertEqual(self.client.get("/api/retrain").status_code, 403)
            job.assert_not_called()
            job.return_value = {"decision": "WAIT"}
            self.assertEqual(client.get("/api/retrain").json(), job.return_value)
            job.assert_called_once()
            os.environ["CRON_SECRET"] = ""
            self.assertEqual(client.get("/api/retrain").status_code, 503)
        connect.assert_not_called()

    def test_study_deletion_requires_personal_invitation(self, connect):
        self.assertEqual(self.client.post("/api/withdraw-study").status_code, 403)
        connect.assert_not_called()
        connect.return_value.__enter__.return_value.execute.return_value.fetchone.return_value = (False,)
        self.assertEqual(self.client.post("/api/withdraw-study",
                         headers={"Authorization":"Bearer p2_" + "z"*32}).status_code, 403)

    def test_no_upload(self, connect):
        data = example()
        self.assertEqual(self.client.post("/api/session", json=data, headers={"Authorization": "wrong"}).status_code, 403)
        self.assertEqual(self.client.get("/api/expire").status_code, 403)
        for bad in (dict(data, consent=False), dict(data, name="extra")):
            self.assertEqual(self.client.post("/api/session", json=bad).status_code, 422)
        data["session"]["trials"][20]["beat_ms"] += 100
        self.assertEqual(self.client.post("/api/session", json=data).status_code, 422)
        data["session"]["trials"].pop()
        self.assertEqual(self.client.post("/api/session", json=data).status_code, 422)
        for call in connect.return_value.__enter__.return_value.execute.call_args_list:
            self.assertIn("pilot_count", call.args[0])

    def test_v2_shared_requires_agreement_and_cannot_train(self, connect):
        db = connect.return_value.__enter__.return_value
        db.execute.return_value.fetchone.side_effect = [(0, "v1-100-timing", None, None, None), ("shared", None)]
        data = dict(example(), consent="timing-v2")
        for bad in (data, dict(data, study_agreed=True, training_opt_in=True),
                    dict(data, study_agreed=True, participant_id=str(uuid4())),
                    dict(data, study_agreed=True, study_group="development"),
                    dict(data, study_agreed=True, training_opt_in="false")):
            self.assertEqual(self.client.post("/api/session", json=bad).status_code, 422)
        connect.assert_not_called()
        result = self.client.post("/api/session", json=dict(data, study_agreed=True))
        self.assertEqual(result.status_code, 200)
        self.assertEqual(len(result.json()["base_model_hash"]), 64)
        self.assertIn("fallback_reason", result.json())
        self.assertFalse(db.execute.call_args.args[1][3])

    def test_personal_order_and_consent(self, connect):
        db = connect.return_value.__enter__.return_value
        db.execute.return_value.fetchone.return_value = ("B", True, "journey", False)
        self.client.headers["Authorization"] = "Bearer p2_" + "x"*32
        data = dict(example("A"), consent="timing-v2", study_agreed=True, training_opt_in=True)
        self.assertEqual(self.client.post("/api/session", json=data).status_code, 422)
        data["session"] = example("B")["session"]
        db.execute.return_value.fetchone.return_value = ("B", True, "control", False)
        self.assertEqual(self.client.post("/api/session", json=data).status_code, 422)
        db.execute.return_value.fetchone.return_value = ("B", False, "journey", False)
        self.assertEqual(self.client.post("/api/session", json=data).status_code, 422)
        db.execute.return_value.fetchone.return_value = None
        self.assertEqual(self.client.get("/api/ready").status_code, 403)

    def test_practice_retry_omissions_and_replays(self, connect):
        session = example()["session"]
        _, original = main.validate_trials(session)
        for t in session["trials"]:
            for k in ("onset_ms", "beat_ms", "cue_ms", "key_ms"):
                t[k] += 2000
        session["trials"].insert(0, dict(example()["session"]["trials"][0], max_frame_ms=60, valid=False))
        self.assertEqual(main.validate_trials(session)[1], original)
        session["trials"][0]["max_frame_ms"] = 15
        with self.assertRaises(ValueError):
            main.validate_trials(session)
        session["trials"].pop(0)
        session["trials"][0]["note"] = 2
        with self.assertRaises(ValueError):
            main.validate_trials(session)
        data = example()
        for t in data["session"]["trials"]:
            if t["block"] == "standard":
                t["key"] = t["key_ms"] = None
        self.assertEqual(self.client.post("/api/session", json=data).status_code, 422)
        self.assertEqual(connect.return_value.__enter__.return_value.execute.call_args.args[1], ("no_baseline",))

    def test_storage_failure(self, connect):
        connect.side_effect = main.psycopg.OperationalError("private error")
        response = self.client.post("/api/session", json=example())
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("private error", response.text)

    def test_quality_flags_keep_personal_result(self, connect):
        db = connect.return_value.__enter__.return_value
        db.execute.return_value.fetchone.side_effect = [(0, "v1-100-timing", None, None, None), ("shared", None)]
        data = dict(example(), consent="timing-v2", study_agreed=True)
        rows = data["session"]["trials"]
        for t in rows:
            if t["block"] == "standard":
                t["key_ms"] = t["beat_ms"] + 130
        for i in reversed(range(50)):
            rows.insert(0, dict(rows[0], note=1, block="practice", max_frame_ms=60, valid=False))
        for i,t in enumerate(rows):
            shift = i*1220 - t["onset_ms"]
            for k in ("onset_ms", "cue_ms", "beat_ms", "key_ms"):
                t[k] += shift
        r = self.client.post("/api/session", json=data)
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json()["unreliable_frames"])
        self.assertTrue(r.json()["unusual_timing"])
        self.assertEqual(r.json()["rejected_trials"], 50)
        self.assertEqual(r.json()["baseline_responses"], 100)


@patch.dict(os.environ, RESEARCH_PASSWORD="research-test-password-1234",
            RESEARCH_DATABASE_URL="mock", PILOT_INVITE="game-only")
@patch("research.reader")
class ResearchTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(main.app, base_url="https://testserver")

    def login(self):
        return self.client.post("/research/login", json={"password": os.environ["RESEARCH_PASSWORD"]})

    def test_public_and_game_access(self, reader):
        for path in ("/research/showcase", "/research/showcase/"+str(uuid4())):
            self.assertEqual(self.client.get(path).status_code, 401)
        self.assertEqual(self.client.get("/research/ui-pilot").status_code, 401)
        self.assertIn("Researcher password", self.client.get("/research").text)
        self.assertEqual(self.client.post("/research/login", json={"password": "game-only"}).status_code, 401)
        for suffix in ("", "/" + str(uuid4())):
            r = self.client.get("/research/sessions"+suffix, headers={"Authorization": "Bearer game-only"})
            self.assertEqual(r.status_code, 401)
            self.assertEqual(r.headers["cache-control"], "no-store")
        reader.assert_not_called()

    def test_ui_summary_counts_people_not_saves(self, reader):
        self.login()
        base = dict(ui_arm="control", stage=None, confirmed=False, hits=None, stopped_rating=None,
                    stopped_round=None, finished_rating=None, finished_round=None, frame_ms=16)
        rows = [base, dict(base, stage=2), dict(base, stage=4, finished_rating=5),
                dict(base, stopped_rating=2), dict(base, hits=dict(standard=60, retest=63, preview=75, wide=71))]
        db = reader.return_value.__enter__.return_value
        db.execute.return_value.fetchall.return_value = rows
        result = self.client.get("/research/ui-pilot?order=A").json()
        self.assertEqual(result["counts"][0], [5, 2, 2, 2, 1, 1, 0])
        self.assertEqual(result["metrics"][0]["means"], [50, None])
        self.assertEqual(result["metrics"][-1]["means"], [11, None])
        self.assertEqual([r["rating"] for r in result["feedback"][0]], [5, 2])
        self.assertNotIn("hits", str(result))
        fast = self.client.get("/research/ui-pilot?frame=fast").json()
        self.assertEqual(fast["counts"], result["counts"])
        self.assertEqual(fast["metrics"][-1]["n"], [0, 0])

    def test_ui_decision_requires_effect_and_precision(self, reader):
        def group(n, finished):
            return [dict(completion=100*int(i < finished), bias=i%2) for i in range(n)]

        arms = [group(200, 100), group(200, 140)]
        self.assertTrue(research.compare(arms, "completion", "", 5)["passed"])
        self.assertTrue(research.compare(arms, "bias", "", 5)["passed"])
        self.assertFalse(research.compare(arms, "completion", "", 15)["passed"])
        self.assertFalse(research.compare([group(10, 0), group(10, 10)], "completion", "", 5)["passed"])
        for row in arms[1]:
            row["bias"] += 6
        self.assertFalse(research.compare(arms, "bias", "", 5)["passed"])

    def test_issue_requires_review_and_authenticated_dashboard(self, reader):
        data = {"review_confirmed": False, "device_check": False}
        headers = {"X-Pilot-Action": "invite"}
        self.assertEqual(self.client.post("/research/invitations", json=data, headers=headers).status_code, 401)
        self.login()
        self.assertEqual(self.client.post("/research/invitations", json=data).status_code, 403)
        self.assertEqual(self.client.post("/research/invitations", json=data, headers=headers).status_code, 422)

    def test_session_and_logout(self, reader):
        r = self.login()
        self.assertEqual(r.status_code, 204)
        for flag in ("httponly", "secure", "samesite=strict"):
            self.assertIn(flag, r.headers["set-cookie"].lower())
        self.assertIn("Predicted vs. observed", self.client.get("/research").text)
        db = reader.return_value.__enter__.return_value
        db.execute.return_value.fetchall.return_value = []
        db.execute.return_value.fetchone.return_value = {"active_id": "v1-100-timing", "paused": False}
        summary = self.client.get("/research/sessions").json()
        self.assertEqual(summary["monitor"]["active_id"], "v1-100-timing")
        self.assertEqual(summary["monitor"]["evaluation"], 30)
        self.assertEqual(summary["monitor"]["per_order"], 10)
        self.assertEqual(summary["sessions"], [])
        self.assertAlmostEqual(summary["synthetic"]["accuracy"], 78.54, places=2)
        self.assertNotIn("session_data", db.execute.call_args.args[0])
        url = "/research/sessions/" + str(uuid4())
        db.execute.return_value.fetchone.return_value = {"session_data": example()["session"]}
        self.assertEqual(len(self.client.get(url).json()["trials"]), 406)
        db.execute.return_value.fetchone.return_value = None
        self.assertEqual(self.client.get(url).status_code, 404)
        self.assertEqual(self.client.post("/research/logout").status_code, 204)
        self.assertEqual(self.client.get(url).status_code, 401)

    def test_closed_when_expired_or_unconfigured(self, reader):
        self.login()
        with patch.object(research, "TTL", -1):
            self.assertEqual(self.client.get("/research/sessions").status_code, 401)
        with patch.dict(os.environ, RESEARCH_PASSWORD=""):
            self.assertEqual(self.client.get("/research/sessions").status_code, 503)
        reader.assert_not_called()


if __name__ == "__main__":
    unittest.main()
