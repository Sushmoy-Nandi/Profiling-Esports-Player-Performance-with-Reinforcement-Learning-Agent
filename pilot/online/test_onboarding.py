"""Run after scripts/build_pilot.py with Playwright and Chrome. No real invites or uploads."""
from playwright.sync_api import sync_playwright


def download(page, button):
    with page.expect_download(timeout=15000) as item:
        page.press(button, "Enter")
    return item.value.path().read_bytes()


def check_card(page):
    """Finish a local session with omissions, wrong keys and a frame retry."""
    page.click("#start")
    page.evaluate("advanceBlock(7,'lag')")
    page.evaluate("advanceBlock(8,'early')")
    page.evaluate("advanceBlock(9,'miss')")
    page.evaluate("advanceBlock(10,'wrong')")
    page.evaluate("advanceBlock(Infinity,'omit')")
    for _ in range(3):
        page.click("#start")
        page.evaluate("advanceBlock(Infinity,'miss')")
    page.wait_for_selector("#rhythmCard")
    assert page.inner_text("#hitRate") == "1%"
    assert page.inner_text("#median") == "+45 ms"  # (-20 + 110) / 2
    assert page.inner_text("#sampleCount") == "2 / 100"
    assert page.inner_text("#wrongCount") == "1" and page.inner_text("#omitCount") == "97"
    assert page.locator("#signature title").count() == 100
    assert "below" in page.inner_text("#outcome")
    assert page.is_hidden("#receipt") and page.is_hidden("#profile")
    for width in (320, 375, 1280):
        page.set_viewport_size({"width": width, "height": 800})
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    png = download(page, "#downloadArt")
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    # A different timing sequence with the same two aggregates must export identical art.
    page.evaluate("""() => {
        const baseline=session.trials.filter(t=>t.valid && t.block==='standard');
        [baseline[0].key_ms,baseline[1].key_ms]=[0,90].map((ms,i)=>baseline[i].beat_ms+ms);
        showCard();
    }""")
    assert download(page, "#downloadArt") == png
    page.evaluate("""() => {
        for(const t of session.trials)t.key=t.key_ms=null;
        showCard();
    }""")
    assert page.inner_text("#hitRate") == "0%" and page.inner_text("#omitCount") == "100"
    assert page.inner_text("#median") == "Not enough taps"
    assert page.inner_text("#sampleCount") == "0 / 100"
    assert page.locator("#signature circle").count() == 100
    assert page.evaluate("describeGains(-1,-4)").startswith("Both settings finished below")
    assert "matched your baseline" in page.inner_text("#outcome")


def check(page):
    page.set_default_timeout(5000)
    errors, uploads = [], []
    page.on("pageerror", lambda e: errors.append(e))
    page.route("**/*", lambda r: r.fulfill(path="build/online/index.html", content_type="text/html; charset=utf-8"))
    arm, pilot, milestones = "journey", False, []
    page.route("**/api/ready", lambda r: r.fulfill(json={"ready": True, "order": order, "can_opt_in": not pilot,
                                                         "ui_version": arm, "ui_pilot": pilot}))

    def record(route):
        milestones.append(route.request.post_data_json)
        route.fulfill(status=204)

    page.route("**/api/ui-response", record)

    def upload(route):
        uploads.append(route.request.post_data_json)
        if len(uploads)%2:
            route.fulfill(status=503, json={"detail": "Offline test"})
        else:
            route.fulfill(json={
                "effective_estimates_cue_pct_motor_ms": {"standard": [80, 22]},
                "gains_pp": {"preview": {"predicted": 2.4, "observed": 0},
                             "wide": {"predicted": -0.1, "observed": 0}},
                "hit_pct": {"standard": 100}, "outside_training_range": False, "served_model_id": "v1-100-timing",
            })

    page.route("**/api/session", upload)
    page.add_init_script("""let pending, now=0;
        const raf=window.requestAnimationFrame.bind(window);
        window.requestAnimationFrame=fn=>{
          if(!["tick","check"].includes(fn.name)) return raf(fn);
          pending=fn;return 1;
        };
        window.advanceBlock=(limit=Infinity,response="hit")=>{
          for(let n=0;pending&&n<9500;n++){
            const frame=pending;
            pending=null;
            frame(now+=16);
            if(session && session.trials.length>=limit)break;
            const dot=document.querySelector("#note");
            if(!dot.hidden && dot.className && parseFloat(dot.style.transform.slice(11))===200){
              if(response==="lag"){now+=80;continue}
              if(response==="omit")continue;
              const left=(dot.className==="left")!==(response==="wrong");
              const event=new KeyboardEvent("keydown",{code:left?"KeyF":"KeyJ"});
              Object.defineProperty(event,"timeStamp",{value:now+(response==="miss"?110:response==="early"?-20:0)});
              document.dispatchEvent(event);
            }
          }
        };
    """)
    page.goto("https://pilot.invalid/")
    assert page.is_visible("#arcadeLink")
    for width in (320, 375, 768, 1280):
        page.set_viewport_size({"width": width, "height": 800})
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    assert page.locator(".map li").count() == 4 and page.is_hidden("#notice")
    page.keyboard.press("j")
    assert page.get_attribute("#keyGuide", "data-side") == "right"
    page.click('button[data-side="left"]')
    assert page.get_attribute("#keyGuide", "data-side") == "left"
    assert page.evaluate("!running && !session && !trial")
    page.click("#start")
    assert page.is_hidden("#lobby") and page.is_visible("#stop")
    page.click("#stop")
    assert page.is_visible("#lobby") and page.is_visible("#start") and not uploads
    page.click("#start")
    page.evaluate("window.dispatchEvent(new Event('blur'))")
    assert page.is_visible("#lobby") and "Focus lost" in page.inner_text("#status")
    assert not uploads

    page.check("#markers")
    page.click("#start")
    page.evaluate("advanceBlock()")
    assert page.inner_text("#completed") == "0 / 400 notes"
    page.click("#start")
    page.evaluate("advanceBlock(6+24)")
    track = page.locator("#track").bounding_box()
    stop = page.locator("#stop").bounding_box()
    assert page.get_attribute("#status", "data-quarter") == "0"
    page.evaluate("advanceBlock(6+25,'lag')")
    assert page.get_attribute("#status", "data-quarter") == "0"
    assert "retrying" in page.inner_text("#feedback")
    # One extra attempt was invalid. A miss and an omission still count.
    for count, response in [(25, "miss"), (50, "omit"), (75, "hit"), (99, "hit")]:
        page.evaluate(f"advanceBlock(7+{count},'{response}')")
        assert page.get_attribute("#status", "data-quarter") == str(count//25)
        assert page.locator("#track").bounding_box() == track
        assert page.locator("#stop").bounding_box() == stop
        assert page.is_hidden("#intermission") and page.is_disabled("#start")
    page.evaluate("advanceBlock()")
    assert page.inner_text("#completed") == "100 / 400 notes"
    page.evaluate("window.dispatchEvent(new Event('blur'))")
    assert page.is_visible("#intermission") and page.is_enabled("#start")
    page.click("#stop")
    assert page.is_visible("#lobby") and page.is_hidden("#intermission") and not uploads
    page.click("#start")
    page.evaluate("advanceBlock()")
    assert page.locator("#postcards .earned").count() == 0
    check_card(page)
    assert not uploads

    for order, opt_in in (("A", False), ("B", True)):
        page.goto("https://pilot.invalid/?case=" + str(opt_in) + "#invite=p2_" + "x"*32)
        page.wait_for_selector("#agree:enabled")
        assert page.is_hidden("#markers")
        page.click("#reviewStudy")
        assert "#invite=" in page.url and page.is_disabled("#start")
        assert not page.is_checked("#agree") and not page.is_checked("#optIn")
        assert "Journey study" in page.inner_text("#entryMode")
        assert page.is_hidden("#progressAgree") and page.is_hidden("#uiNotice")
        page.check("#agree")
        if opt_in:
            page.check("#optIn")
        page.click("#start")
        page.wait_for_selector("#lobby", state="hidden")
        for block in range(5):
            if block:
                page.click("#start")
                assert page.get_attribute("#status", "data-quarter") is None
            page.evaluate("advanceBlock()")
            assert page.is_visible("#intermission") and page.is_hidden("#track")
            assert page.is_hidden("#feedback")
            assert page.inner_text("#completed") == f"{block*100} / 400 notes"
            assert page.locator("#postcards .earned").count() == block
            if block < 4:
                assert page.is_hidden("#rhythmCard") and page.is_hidden("#exports")
                assert page.is_enabled("#stop") and page.is_enabled("#start")
                assert f"{(4-block)*2} min" in page.inner_text("#remaining")
                assert ["Sunrise","Ocean","City","Midnight"][block] in page.inner_text("#status")
        page.wait_for_selector("#retry")
        page.wait_for_selector("#rhythmCard")
        assert page.is_hidden("#profile") and "unconfirmed" in page.inner_text("#status")
        assert page.inner_text("#hitRate") == "100%" and page.inner_text("#median") == "0 ms"
        assert page.inner_text("#sampleCount") == "100 / 100"
        assert page.is_hidden("#start") and page.is_visible("#save")
        assert "Journey complete" in page.inner_text("#breakTitle")
        payload = uploads[-1]
        assert payload["training_opt_in"] is opt_in and payload["study_agreed"]
        trials = payload["session"]["trials"]
        middle = ["preview", "wide"] if order == "A" else ["wide", "preview"]
        assert [t["block"] for t in trials] == ["practice"]*6 + [
            name for name in ("standard", *middle, "retest") for _ in range(100)]
        assert all(t["valid"] and t["key_ms"] == t["beat_ms"] for t in trials)
        page.click("#retry")
        page.wait_for_selector("#profile")
        assert uploads[-1] == payload and "Session saved" in page.inner_text("#status")
        assert ("Model permission recorded" in page.inner_text("#status")) == opt_in
        assert "ui_consent" not in payload and "progress_consent" not in payload
        assert "+2.4 pp" in page.inner_text("#gains") and "80.0%" in page.inner_text("#estimates")
        report = download(page, "#downloadReport")
        artwork = download(page, "#downloadArt")
        assert b"Timing signature" in report and b"v1-100-timing" in report
        for forbidden in [b"<script", b"invite=", b"p2_", payload["receipt"].encode(),
                          b"key_ms", b"participant_id", b"training_opt_in"]:
            assert forbidden not in report and forbidden not in artwork
        if opt_in:
            assert artwork == previous_art
        previous_art = artwork
    assert len(uploads) == 4 and not errors and not milestones, errors
    # A link visit is a status lookup. Only Start with study consent registers a browser.
    states = ["paused", "open", "check_cookie", "registered", "registered"]
    flags = []

    def join(route):
        req = route.request
        assert req.headers["authorization"] == "Journey"
        assert req.post_data_json["code"] == "join-code"
        flags.append(req.post_data_json["study_agreed"])
        route.fulfill(json={"state": states.pop(0)})

    page.route("**/api/join", join)
    page.goto("https://pilot.invalid/join#code=join-code")
    page.wait_for_selector("#joinMessage")
    assert page.is_hidden("#notice") and page.is_hidden("#start")
    assert page.inner_text("#reviewStudy") == "Open local practice"
    page.reload()
    page.wait_for_selector("#agree:enabled")
    assert page.is_visible("#joinNotice") and page.is_hidden("#manage")
    assert page.is_disabled("#start") and not page.is_checked("#optIn")
    page.check("#agree")
    page.check("#optIn")
    page.select_option("#consentLanguage", "bn")
    assert "১৮ বছর" in page.inner_text("#notice")
    assert page.is_disabled("#start") and not page.is_checked("#agree") and not page.is_checked("#optIn")
    assert page.locator("#notice nav a").nth(1).get_attribute("href") == "/consent?lang=bn"
    assert flags == [False, False]
    page.check("#agree")
    page.check("#optIn")
    page.click("#start")
    page.wait_for_selector("#stop:enabled")
    assert flags == [False, False, True, True]
    for block in range(5):
        if block:
            page.click("#start")
        page.evaluate("advanceBlock()")
    page.wait_for_selector("#retry")
    page.click("#retry")
    page.wait_for_selector("#profile")
    assert uploads[-2] == uploads[-1] and uploads[-1]["training_opt_in"]
    assert uploads[-1]["notice_language"] == "bn"
    assert "join-code" not in str(uploads[-1]) and not milestones
    page.reload()
    page.wait_for_selector("#agree:enabled")
    assert page.is_visible("#manage") and not page.is_checked("#optIn")
    assert not flags[-1] and not states
    pilot = True
    page.goto("https://pilot.invalid/?stop#invite=p2_" + "s"*32)
    page.wait_for_selector("#agree:enabled")
    page.check("#agree")
    page.click("#start")
    page.wait_for_selector("#stop:enabled")
    page.evaluate("advanceBlock()")
    page.click("#stop")
    assert page.is_visible("#survey") and not milestones and len(uploads) == 6
    assert page.get_attribute("#arcadeLink", "href") is None
    page.select_option("#rating", "3")
    page.click("#sendSurvey")
    page.get_by_text("Thank you for your feedback.").wait_for()
    assert milestones.pop() == dict(permission="feedback-v1", outcome="stopped", rating=3, longest=None)

    from test_api import main
    from esports_profiling.rl.telemetry import timing_features
    import numpy as np
    for order in ("A", "B"):
        for arm in ("control", "journey"):
            page.goto("https://pilot.invalid/?case="+arm+order+"#invite=p2_"+"z"*32+"&order=B")
            page.wait_for_selector("#agree:enabled")
            assert page.is_visible("#lobby") == (arm == "journey")
            assert page.is_hidden("#optIn") and page.is_hidden("#markers")
            assert not page.is_checked("#progressAgree")
            page.check("#agree")
            page.check("#progressAgree")
            page.evaluate("() => {let seed=123; Math.random=()=> (seed=seed*16807%2147483647)/2147483647}")
            page.click("#start")
            page.wait_for_selector("#stop:enabled")
            for block in range(5):
                assert page.get_attribute("#arcadeLink", "href") is None
                if block:
                    page.click("#start")
                if block == 1:
                    page.evaluate("advanceBlock(7,'lag')")
                    page.evaluate("advanceBlock(8,'early')")
                    page.evaluate("advanceBlock(9,'omit')")
                page.evaluate("advanceBlock()")
                assert page.is_visible("#intermission") == (arm == "journey")
            page.wait_for_selector("#retry")
            assert page.get_attribute("#arcadeLink", "href") is None
            assert page.is_visible("#survey")
            assert [m["completed"] for m in milestones] == list(range(5))
            milestones.clear()
            page.click("#retry")
            page.wait_for_selector("#classicProfile" if arm == "control" else "#profile")
            assert page.get_attribute("#arcadeLink", "href") == "/arcade"
            assert "noreferrer" in page.get_attribute("#arcadeLink", "rel")
            assert page.is_visible("#rhythmCard") == (arm == "journey")
            data = uploads[-1]
            assert data == uploads[-2] and not data["training_opt_in"] and not milestones
            assert data["progress_consent"] == "progress-v1" and data["ui_consent"] == "ui-v1"
            session = data["session"]
            assert session["order"] == order and len(session["trials"]) == 407
            offsets, fingerprint = main.validate_trials(session)
            baseline = [t for t in session["trials"] if t["valid"] and t["block"] == "standard"]
            taps = np.array([[np.nan if t["key"] is None else t["key_ms"]-t["beat_ms"] for t in baseline]])
            wrong = np.array([[t["key"] is not None and t["key"] != t["target"] for t in baseline]])
            features = timing_features(taps, wrong).tolist()
            prediction = main.score_session(session, main.conditions, main.model)
            result = session, offsets, fingerprint, features, prediction
            if arm == "control":
                reference = result
            else:
                assert reference == result
    assert not errors, errors


def check_arcade(page):
    requests, errors = [], []
    page.on("pageerror", lambda e: errors.append(e))
    page.on("request", lambda req: requests.append(req.url))
    page.route("**/*", lambda r: r.fulfill(path="build/online/arcade.html", content_type="text/html; charset=utf-8"))
    page.add_init_script("""let clock=0;
        performance.now=()=>clock;
        const raf=window.requestAnimationFrame.bind(window);
        window.requestAnimationFrame=fn=>fn.name==="loop"?123:raf(fn);
        window.step=t=>{clock=t;loop(t)};
    """)
    page.goto("https://pilot.invalid/arcade")
    page.click("#sound")
    page.click("#action")
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    page.evaluate("step(1450)")
    page.keyboard.press(page.evaluate("notes[0].side?'j':'f'"))
    assert page.inner_text("#score") == "000100"
    page.keyboard.press("Escape")
    assert page.inner_text("#action") == "Resume"
    page.click("#action")
    page.evaluate("step(2050)")
    page.tap(page.evaluate("notes[1].side?'#right':'#left'"))
    assert page.inner_text("#score") == "000200"
    page.evaluate("step(16000)")
    assert "120 BPM" in page.inner_text("#stage")
    page.evaluate("step(28000)")
    assert "150 BPM" in page.inner_text("#stage")
    page.evaluate("step(38000)")
    assert "2 / 72 hits" in page.text_content("#banner")
    page.click("#action")
    assert page.inner_text("#score") == "000000"
    page.evaluate("window.dispatchEvent(new Event('blur'))")
    assert page.inner_text("#action") == "Resume"
    assert requests == ["https://pilot.invalid/arcade"] and not errors, (requests, errors)


def check_showcase(page):
    requests, errors = [], []
    page.on("pageerror", lambda error: errors.append(error))
    page.on("request", lambda req: requests.append(req.url))
    def game_page(route):
        filename = route.request.url.rsplit("/", 1)[-1]
        route.fulfill(path=f"build/online/{filename}.html", content_type="text/html; charset=utf-8")

    for game in ("showcase", "penalty"):
        page.route("**/" + game, game_page)
    page.add_init_script("""let now=0;
        performance.now=()=>now;
        const raf=window.requestAnimationFrame.bind(window);
        window.requestAnimationFrame=fn=>fn.name==="loop"?123:raf(fn);
        window.advance=ms=>{now=origin+ms;loop(now)};""")
    page.goto("https://pilot.invalid/showcase")
    assert page.evaluate("predict(net.example).every((v,i)=>Math.abs(v-net.expected[i])<1e-4)")
    for mode in ("quick", "watch", "duel"):
        page.click(f'[data-mode="{mode}"]')
        page.evaluate("advance(800)")
        if mode == "watch":
            assert page.inner_text("#action").startswith("Q-values")
            assert page.evaluate("ai.every(a=>a.trace.every(s=>s.choice===s.q.indexOf(Math.max(...s.q))))")
            page.keyboard.press("f")
            assert page.evaluate("human.length") == 0
        else:
            page.keyboard.press("Escape")
            assert page.is_visible("#resume")
            page.click("#resume")
            page.evaluate("advance(950)")
            page.tap(page.evaluate("targets[0]===1?'#right':'#left'"))
            page.keyboard.press("f")
            assert page.evaluate("human.length===1 && human[0].hit")
            page.evaluate("""for(let i=1;i<20;i++){
                advance(i*1250+950+(i-10)*7);
                press(targets[i]);
            }""")
        page.evaluate("advance(25000)")
        assert page.is_visible("#result") and page.locator("#log tbody tr").count() == 20
        if mode == "watch":
            page.select_option("#pick", "19")
            assert page.locator("#trace tr").count() == page.evaluate("ai[19].trace.length")
        else:
            assert "Cue reliability" in page.inner_text("#recap")
            assert page.evaluate("hits(human)") == 16
            if mode == "duel":
                assert page.inner_text("#headline").endswith(page.evaluate("'16 : '+hits(ai)"))
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        page.click("#again")
        page.evaluate("advance(25000)")
        if mode != "watch":
            assert "Too few presses" in page.inner_text("#recap")
        page.click("#result .back")
    assert requests == ["https://pilot.invalid/showcase"] and not errors, (requests, errors)
    uploads = []

    def save(route):
        uploads.append(route.request.post_data_json)
        if len(uploads) == 1:
            route.fulfill(status=503)
        else:
            route.fulfill(json={"round_id": "d62d165d-7188-4a9e-bb49-789044662e6d"})

    page.route("**/api/showcase", save)
    page.route("**/api/showcase/remove", lambda r: r.fulfill(status=204))
    page.click('[data-mode="watch"]')
    page.evaluate("advance(25000)")
    assert page.inner_text("#saveStatus").endswith("No upload")
    page.click("#result .back")
    assert not uploads and not page.is_checked("#share")
    page.check("#share")
    page.click('[data-mode="duel"]')
    page.evaluate("advance(25000)")
    page.click("#retrySave")
    page.get_by_text("Saved to Showcase Analytics", exact=False).wait_for()
    assert len(uploads) == 2 and uploads[0] == uploads[1]
    assert uploads[0]["game"] == "rhythm" and uploads[0]["consent"] == "showcase-v1" and len(uploads[0]["notes"]) == 20
    page.click("#removeSave")
    page.get_by_text("Removed from the dashboard.").wait_for()
    page.click("#again")
    page.evaluate("advance(25000)")
    assert len(uploads) == 2 and not errors, errors

    page.click("#penaltyLink")
    page.wait_for_url("**/penalty")
    assert page.get_by_role("heading", name="Penalty Shootout").is_visible()
    assert page.is_visible("#shareBox") and not page.is_checked("#share")
    for mode in ("quick", "watch", "duel"):
        page.click(f'[data-mode="{mode}"]')
        page.evaluate("advance(950)")
        if mode == "watch":
            assert page.inner_text("#action").startswith("Q-values")
        else:
            page.tap(page.evaluate("targets[0]===1?'#right':'#left'"))
            assert page.evaluate("human[0].hit")
            assert page.locator("#keeper").get_attribute("data-dive") in {"left", "right"}
            page.evaluate("""for(let i=1;i<20;i++){
                advance(i*1250+950+(i-10)*7);
                press(targets[i]);
            }""")
        page.evaluate("advance(25000)")
        assert page.locator("#log tbody tr").count() == 20
        if mode == "watch":
            page.select_option("#pick", "19")
            assert page.locator("#trace tr").count() == page.evaluate("ai[19].trace.length")
        else:
            assert "accuracy for penalty gameplay is unknown" in page.inner_text("#recap").lower()
            assert page.inner_text("#saveStatus") == "Local result · No upload"
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        page.click("#result .back")
    assert len(uploads) == 2
    page.check("#share")
    page.click('[data-mode="quick"]')
    page.evaluate("""for(let i=0;i<20;i++){
        advance(i*1250+950+(i-10)*7);
        press(targets[i]);
    }""")
    page.evaluate("advance(25000)")
    page.get_by_text("Saved to Showcase Analytics", exact=False).wait_for()
    assert uploads[-1]["game"] == "penalty" and len(uploads[-1]["notes"]) == 20
    assert not page.is_checked("#share")
    page.click("#removeSave")
    page.get_by_text("Removed from the dashboard.").wait_for()
    for game in ("penalty", "rhythm"):
        if game == "rhythm":
            page.click("#rhythmLink")
            page.wait_for_url("**/showcase")
        else:
            page.click("#result .back")
        page.check("#share")
        page.click('[data-mode="watch"]')
        page.evaluate("advance(25000)")
        page.get_by_text("Saved to Showcase Analytics", exact=False).wait_for()
        assert uploads[-1]["game"] == game and uploads[-1]["mode"] == "watch"
        assert len(uploads[-1]["notes"]) == 20 and "key" not in uploads[-1]["notes"][0]
        assert uploads[-1]["notes"][0]["votes"] == page.evaluate("ai[0].trace.map(s=>s.evidence)")
        assert not page.is_checked("#share")
    page.click("#result .back")
    assert page.get_by_role("heading", name="Rhythm Game AI").is_visible()
    assert len(uploads) == 5 and not errors, errors


def check_documents(page):
    page.set_default_timeout(5000)
    page.route("**/*", lambda r: r.fulfill(path="build/online/" + r.request.url.split("/")[-1].split("?")[0]
                                            + ".html", content_type="text/html; charset=utf-8"))
    page.goto("https://pilot.invalid/consent?lang=bn")
    assert page.inner_text("h1") == "সম্মতিপত্র"
    assert page.is_hidden("article[lang=en]") and page.is_visible("article[lang=bn]")
    page.click("footer a")
    page.wait_for_selector("#delete")
    assert page.url.endswith("/privacy?lang=bn#delete")
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    page.click("#en")
    assert "privately" in page.inner_text("#delete")
    assert page.is_hidden("article[lang=bn]")
    page.click("nav a:first-child")
    assert page.inner_text("h1") == "Study information"


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        check_documents(browser.new_page(viewport={"width": 320, "height": 700}))
        check(browser.new_page())
        check_arcade(browser.new_page(has_touch=True, viewport={"width": 320, "height": 700}))
        check_showcase(browser.new_page(has_touch=True, viewport={"width": 320, "height": 700}))
        browser.close()
    print("Study parity for both orders, consent, milestones, exports and isolated Arcade controls passed.")
