# Two-lane timing pilot

This is a prototype for device checks and a future study. No participant study has been run. Before collecting any participant data, follow the applicable institutional review and consent process, including a plan for storage, access and deletion. The public Streamlit app reads only synthetic results.

## Step 23 · Ethics and bilingual consent

Apply [ethics.sql](online/ethics.sql) after [common.sql](online/common.sql). Use the [protocol](../docs/ethics/research_protocol.md), [self-assessment](../docs/ethics/ethics_self_assessment.md) and a **private copy** of the [review record](../docs/ethics/review_record.md) to document the applicable decision.

1. Review the [study guide](https://two-lane-timing-pilot.vercel.app/research-information), [consent form](https://two-lane-timing-pilot.vercel.app/consent) and [privacy notice](https://two-lane-timing-pilot.vercel.app/privacy) in English and বাংলা. The build reads the two language sections of each participant Markdown file. Keep each paragraph on one line and use level-three headings within each language.
2. These public copies can be printed or saved as PDF. The actual choices appear on the invitation, with separate unchecked study and optional model permissions. Changing language clears selections. Completed plays from notice 1 record the selected language alongside timing-v2. Never infer a language for older records.
3. In **Participant invitations → Ethics review checklist**, save only verified items. The server stores the four common-link checks and last update time. Saving incomplete checks pauses registration. Saving complete checks leaves a paused link paused. The checklist cannot provide external approval. Private invitation confirmations are separate.
4. Participants can reopen the invitation to withdraw model permission or delete linked records. The [private request template](https://two-lane-timing-pilot.vercel.app/privacy?lang=bn#delete) only copies a message. The participant contacts the inviter privately. Follow the [data management plan](../docs/ethics/data_management_plan.md) for verification and lost access.

## Step 22 · Common Journey link

Apply [common.sql](online/common.sql) as owner in one transaction after [journey.sql](online/journey.sql). The link starts paused. Reapplying the migration preserves its code, state and counts.

1. Sign in to [Timing Lab](https://two-lane-timing-pilot.vercel.app/research) and find **Common Journey link**. Until recruitment opens, the page explains that registration is paused and offers local practice. Practice never counts toward training.
2. After saving all Step 23 checks, when the applicable review covers common recruitment, cookie storage and optional model use, open **Manage registration**, set the total limit, confirm the review and select **Open registration**. Use **Copy link** to send the same complete URL to friends. The fragment is the common enrollment code. Keep it out of public repositories. Anyone with this link can join while it is open.
3. Each adult should use their own desktop browser profile. Opening the page only checks availability. After study agreement and Start, the server verifies that a secure HttpOnly cookie works, creates a random participant ID and assigns a group and block order. The browser gets no individual invitation in its address bar. The registration and agreement persist even if the person stops. Unfinished gameplay is discarded. Training consent is separate and starts unchecked on each visit.
4. Return in the same browser for repeat sessions, withdrawal or deletion. Registrations and cookies last up to 90 days. Shared browser profiles can merge people. Clearing cookies or changing browsers can create duplicates. Use a single recruitment method per person. Keep the receipt for deletion requests if browser access is lost.

The default limit is 150 new registrations overall and 12 per minute across the study. Retries and returning players consume no new slots. The total includes deleted registrations. **Pause** stops new signups. **Rotate link** changes the code for new signups while retaining the current limit, count and pause setting. Both preserve existing participants’ access. To check the flow without human data, run the Step 19 tests, which include the disposable Step 22 integration tests.

## Invite a player

The [public game](https://two-lane-timing-pilot.vercel.app/) is practice only. Use a desktop keyboard. Existing shared invitations still provide individual reports and appear in the private session list. They cannot contribute to model training or evaluation.

1. Sign in to [Timing Lab](https://two-lane-timing-pilot.vercel.app/research) and open **Create a private link**. For hardware checks use **Create device test link**. These sessions never qualify for adaptation.
2. Confirm the applicable review has actually been completed before using **Create Journey participant link**. Copy the full link, including the fragment. Send it privately to one eligible adult. Save the link securely if you need to resend it. The database keeps a digest and cannot recover the link.
3. Reuse that link for repeat visits. Personal links expire 90 days after issuance. Each has a random participant ID, a fixed group and a server-assigned order. Within each group, the less frequently issued order is chosen, with A first on ties. This balances invitations. Actual completions may differ. Issuing two links to one person or sharing one link across people invalidates participant counts.
4. New uploads require adult study consent under `timing-v2`. The separate model-use checkbox is optional and starts unchecked on personal links. Declining it still gives the player a report. Earlier `timing-v1` reports remain unchanged.

The player checks the consent box, plays all blocks and keeps the receipt. The final block triggers upload. If the network fails, keep the tab open and retry with the same receipt. A duplicate receipt cannot create a second row. Stop before completion discards the in-memory session. A downloaded file is optional.

FastAPI validates the submission and applies the frozen model. The Neon table `public.pilot_sessions` stores the receipt, server time, consent version, trials and computed report. Only the study owner should access participant records. To inspect results in the Neon SQL Editor without retrieving raw trials, run

```sql
SELECT created_at, receipt, report->>'order' AS block_order,
       report->'hit_pct' AS scores, report->'effective_estimates_cue_pct_motor_ms' AS profile,
       report->'gains_pp' AS gains, report->>'outside_training_range' AS outside_range
FROM public.pilot_sessions ORDER BY created_at DESC;
```

To withdraw from model use, reopen the personal link and expand **Manage consent and study records**. Confirm withdrawal. It immediately excludes all linked sessions from future training and evaluation and prevents new opt-ins on this code. Prior reports remain available for the original study. For a lost or expired link the study owner can verify the receipt and set `withdrawn_at` on the associated `pilot_invites` row. Use **Leave study and delete sessions** to delete all records tied to that personal link. For requests without a link, verify the receipt and delete the requested records and private exports. The eligibility view reflects deletions immediately. The daily 04:00 UTC cleanup removes sessions after 90 days and expired invitation mappings once no sessions depend on them. Check logs for failures.

## Step 11 eligibility and quality

The owner can inspect `public.pilot_eligible` for the first qualifying session per participant. It is the input boundary for adaptation. No human model is fitted in Step 11. New personal links enter development unless a frozen validation round is pending. Existing codes retain their original group. Summaries and CSV exports can contain excluded sessions, so do not use them as training input.

- The server checks every practice note, retry, block, key, cue and frame against the protocol. A missing press is a miss. Zero baseline responses, wrong order, invalid trials and incomplete recordings are rejected. Aggregate counters record these rejected attempts and duplicate receipts without storing their gameplay. Unauthenticated or malformed requests are rejected before this counting stage.
- Replaying the same scored targets, keys and signed offsets under a new receipt cannot generate another eligible record. Repeat sessions remain report-only. A retry with a changed payload on an existing receipt fails. The selection is permanent for that session, so a later attempt is never promoted when a record expires.
- More than 10% invalid frames across attempted notes excludes the session from adaptation. A baseline median offset beyond ±100 ms or a profile outside training range is flagged for review and still counted when otherwise eligible. These engineering defaults are configurable before the study. Device latency and browser self-reporting remain limitations.
- New reports include the protocol, feature version, SHA-256 of the deployed weights, serving model ID and fallback reason. An unsupported baseline retains V1 and records the fallback reason.

## Step 12 · Offline human adaptation

The local trainer fits a separate ridge correction for each predicted gain, preserving the original cue reliability, motor variability and policy. It recomputes V1 from the 100 valid standard notes, then uses the observed preview and window hit rates minus the standard hit rate as targets. Retest scores appear only in aggregate repeatability checks.

From the project root with Python 3.11 or newer, build the frozen weights and run a development comparison.

```powershell
python -m pip install -e ".[adaptation,eda]"
python scripts/build_pilot.py
python scripts/train_adaptation.py --source synthetic
python scripts/train_adaptation.py --source human
```

The synthetic command simulates 60 new fixed-rule players without database access. The human command uses a read-only transaction via `ADAPTATION_DATABASE_URL` or the local Neon `.env.local` file. The connection needs read access to `pilot_training`. The query restricts the view to the development group. It never uses stored forecasts as labels. No evaluation rows or per-player training files are exported.

Each source writes to its own ignored `build/adaptation/<source>/` directory. A `WAIT` status in `summary.json` means no new candidate was fitted. The default minimum is 40 eligible development participants. The trainer also waits for at least 10 supported profiles for nested validation. A completed run writes a versioned JSON file with two regression heads, feature order, scaling, penalties and the V1 weights hash. Use only the model ID from the current summary. Keep coefficients private and remove stale local outputs when consent or eligibility changes.

Every unique participant contributes one row to one outer validation fold. Inner folds choose penalties by gain MAE. Each training fold fits its own scaling. The reported scores compare V1, the training mean, hit-rate-only linear regression and V2 on the same outer folds. Out-of-range profiles retain the original V1 forecast and count toward reported errors. These are development results. Only independent evaluation can qualify a candidate for activation.

## Step 13 · One decision per frozen candidate

The [validation criteria](../src/esports_profiling/rl/validate_adaptation.py) return a decision. Step 14 commits a new version only on a passing verdict.

From the repository root, after building the Step 12 weights, use the [validation runner](../scripts/validate_adaptation.py).

```powershell
python -m scripts.validate_adaptation --source synthetic
python -m scripts.validate_adaptation --source human
```

The synthetic command trains on 60 simulated profiles and checks 30 fresh fixed-rule players. The A/B labels exercise subgroup checks without modeling human fatigue or practice effects. It always returns `DRY_RUN` with a separate statistical verdict. No Neon credentials are used in this mode.

The human command previews a round in a transaction that always rolls back and writes a private aggregate report to `build/adaptation/human/validation.json`. It requires access to eligible pilot data, invitations, the validation ledger and locks for the final eligibility check. Run it under the study owner's local environment, never with the public game credentials. The command does not run on every submission.

1. **Development.** Below 20 participants the command reports progress only. With 20–39, it also reports V1 errors, order counts, frame retries, timing flags and retest changes. Check the provisional [settings](../configs/rl.toml) before freezing. Set `powered_minimum` if a power analysis calls for a larger independent cohort.
2. **Freeze.** At 40 or more eligible development participants, refit once using the Step 12 grouped procedure. Freeze the candidate, hit-rate-only regression, base hash, cutoff, configuration and eligibility snapshot. The restricted `pilot_validation` table allows one pending round. Re-running while waiting does not refit the model.
3. **Recruit.** Use fresh personal links for new people. The dashboard assigns these to the pending round and hides their records until the decision. Reusing a participant's original link preserves their assignment. Do not give returning participants new codes. The readiness check uses counts only. The earliest eligible chronological group meeting the total and both order minimums is selected before reading gains.
4. **Evaluate.** At least 30 new participants and at least 10 per order are required. The runner checks the project and API test suites, recomputes baseline-only forecasts and scores the same people under V1, active, candidate and the frozen hit-only control. A paired bootstrap uses 2,000 participant resamples. Both gains travel together. The report includes per-order metrics, the 95% interval and every failed criterion.
5. **Decide.** `WAIT` leaves the round pending. `KEEP` closes it without recommending a change. `ACTIVATE` records that every criterion passed. Activation changes the serving pointer without redeploying the app. After a decision, recruit at least 20 new development participants and still meet the 40-person minimum. Used evaluation invitations stay bound to their original round.

Promotion requires at least 1 pp lower MAE and a strictly positive lower confidence bound. Pooled RMSE and regret cannot increase, and decision agreement cannot decrease. Each intervention can lose at most 0.5 pp of MAE and each order at most 1 pp. Candidate MAE must also match or beat V1 and hit rate alone. Eligibility changes, incompatible weights, invalid measurements and test failures block promotion. Database failures roll back the transaction. Only committed verdicts count.

For a new installation apply [step13.sql](online/step13.sql) after Step 11. Run `python pilot/online/test_step13.py` to exercise the three-round PostgreSQL test with a disposable schema and rollback. Never use the synthetic result as human evidence.

## Step 14 · Weekly retraining and deployment

Vercel calls `GET /api/retrain` every Monday at 06:00 UTC with the production cron secret. The daily expiry job remains at 04:00 UTC. A transaction lock prevents concurrent runs and a UTC Monday key prevents duplicate decisions. A failed transaction can be retried. When enabled, a successful check consumes the week even when the outcome is `WAIT`.

The trainer reads nine baseline features, outcomes and eligibility metadata from `pilot_training`. It never receives the raw trial logs. A pending candidate stays frozen in `pilot_validation`. The weekly job checks the consent snapshot, base weights, serving version and validation criteria before activating a candidate. The version registry holds JSON coefficients and aggregate metrics. FastAPI reads the active version once on submission, and the stored report retains the actual model ID. Expiry and withdrawal exclude data from subsequent fits. Affected versions are retired as described in Step 15.

### Release procedure

1. Create a separate PostgreSQL login `pilot_trainer` without owner privileges. Apply [model_registry.sql](online/model_registry.sql), [monitor.sql](online/monitor.sql), [engagement.sql](online/engagement.sql), [journey.sql](online/journey.sql), [common.sql](online/common.sql) and [ethics.sql](online/ethics.sql) as owner after the earlier migrations. Configure its pooled URL as the sensitive production variable `TRAINING_DATABASE_URL`. Keep `AUTO_PROMOTE` unset for the first deployment.
2. Use the **pilot-release** artifact of the passing **Pilot CI** run for the intended main commit. CI runs the unit tests, leakage and parity checks, API tests and disposable PostgreSQL replay without production credentials. Extract the artifact into a clean directory linked to the existing Vercel project. Local builds lack the CI manifest and cannot commit weekly runs.
3. Bootstrap V1 once, from the repository root with owner credentials in the local environment and the tested bundle under `build/online`. Check that its V1 hash matches the existing deployment. Run the following in Python.

```python
import sys
sys.path.insert(0, "build/online")
from main import config
from retrain import initialize, verified_release
from scripts.train_adaptation import connect
assert verified_release()
with connect() as db:
    initialize(db, config)
```

4. Deploy the verified directory with `vercel deploy --prod`. Call the production route privately with the cron Bearer header. Confirm `dry_run=true`, the expected decision and an unchanged active pointer and run ledger. After replay and rollback tests pass, set production `AUTO_PROMOTE=true` and redeploy that same artifact. Remove the flag or set it to `false` and redeploy to pause commits. Code, schema or base weight changes require a tested release and compatible registry migration.

Inspect the committed state as owner with

```sql
SELECT active_id, previous_id FROM public.active_model;
SELECT week_start, completed_at, result FROM public.training_runs ORDER BY week_start DESC LIMIT 5;
```

## Step 15 · Monitoring and rollback

Apply [monitor.sql](online/monitor.sql) after the registry migration and before deploying the tested API. The initial deployment starts on V1 with no previous model. The dashboard shows the deployment, promotion switch, last check and most recent decision separately. Validation errors, agreement and regret refer to the group held out for that decision. A pending cohort exposes counts only. **Served version** filters the historical session list, overview and summary CSV. The original report, including any fallback, is retained on an exact retry.

When a previous model exists, FastAPI scores both on the same baseline. Neon stores the comparison privately only for a consenting, eligible first session. Every 20 new participants under the same pair of versions form a separate batch. Each contributes the mean absolute error of the two gain predictions. A batch MAE more than 1 percentage point worse than the previous version triggers rollback and pauses promotions. A difference of exactly 1 pp does not. The threshold is provisional. Pending evaluation results stay hidden on the dashboard until that round closes.

The API checks model identity, schema, coefficients and forecasts. A failed version is disabled. The previous valid model takes over, with bundled V1 as the last fallback. A normal out-of-range profile uses V1 without disabling a healthy model. Storage failure still requires a retry with the same receipt. A rollback event records model IDs and the reason. Earlier sessions retain the prediction they received.

The restricted `pilot_members` table links the training and selected evaluation receipts to each candidate. Withdrawing model permission erases that participant's links and shadow forecasts and removes them from training. Affected pending candidates are cancelled and affected serving versions are retired. The original report remains for the study until deletion or expiry. Leaving the study deletes the sessions and invitation. The daily 90-day cleanup also removes expired sessions and triggers retirement. Aggregates and retired registry records are kept for audit. Deleting a session does not erase private downloads held outside Neon.

### Operator controls

Use the database owner locally with the tested weights in `build/online`. Review the dashboard before running either command. Replace the example ID with the exact current ID. A stale ID aborts the operation.

```powershell
python -m scripts.pilot_control rollback --expect v2-human-EXAMPLE
# After investigating the alert, verify the current version again.
python -m scripts.pilot_control resume --expect v1-100-timing
```

Rollback disables the failed ID and pauses promotion. Resume clears the database pause only. Setting production `AUTO_PROMOTE=false` and redeploying the same verified bundle keeps scheduled runs in dry-run mode even after resume. Safety rollback and withdrawal remain active. No rollback controls are exposed to the browser.

## Step 19 · Interface comparison

Apply [engagement.sql](online/engagement.sql) as owner in one transaction after [monitor.sql](online/monitor.sql) before serving this build. Shared links stay on Control. Personal study invitations use Journey from Step 21. The 25-note markers remain local only.

1. Observe 5–8 consenting volunteers on individual device-test links. Ask when it felt repetitive, whether the remaining time was clear and whether the card was meaningful. Avoid coaching scores. Tally observations in aggregate. Device sessions are excluded from the randomized comparison and model data.
2. Before recruiting a separate sample, confirm review, the updated participant notice and the analysis plan. Freeze the sample size, margins, observation period and handling of missing data. In **Create a private link**, confirm the UI review and choose **Create randomized UI pilot link**. Issue exactly one private link per person. Reuse it even after a restart. The server blocks new UI invitations during an open validation round. It balances invitations by UI and then block order within UI, breaking ties randomly.
3. In **Interface A/B pilot**, compare Control with Journey (lobby, breaks and card). The server records `ui_version` separately from block order. Both arms use the existing test cohort with no training permission, validation membership or rollback pairs. Model forecasts still run on completed sessions. The same game loop, 6 practice notes and four 100-note blocks run in both arms.

**Completion.** The optional `progress-v1` checkbox permits one highest milestone per link, starting after the display check. Four finished rounds count even if saving fails. A successful save with progress permission confirms a missing final milestone. Without permission, no progress is sent and the play is excluded from both sides of the rate. Network loss, voluntary participation, link sharing and repeats can bias this estimate. Do not infer dropout from issued links or missing saves. Stop discards unfinished trials. Optional `feedback-v1` responses keep the first answer per question separately for stopped and finished attempts. Reopening a link and deleting the study also deletes these records. Daily cleanup expires responses within the same 90-day retention policy.

**Quality.** Each link contributes its first completed, validated upload, including plays without milestone permission. Baseline offsets use all recorded responses, including wrong lanes. Spread is the population SD within a player. Wrong keys and omissions use all 100 valid baseline notes. Invalid frames use all attempts including practice. Breaks average the four gaps between blocks after subtracting the 300 ms feedback interval. Retest, preview and window changes are observed hit rates minus baseline. Inspect order and frame time separately. Frame time is known only for saved plays.

**Provisional decision rule.** [research.py](online/research.py) uses 200 participants per arm per measure as a planning floor, roughly ±10 percentage points of worst-case precision for a completion difference. Confirm power against expected completion and timing dispersion before recruitment. Require the lower 95% confidence limit on Journey’s completion improvement to reach +5 pp. Require the full 95% interval within ±5 ms for offset and spread, ±5 pp for baseline and three changes, ±3 pp for wrong lanes and omissions, ±2 pp for invalid frames and ±10 seconds for breaks. Completion uses a Newcombe interval from Wilson limits. Timing uses independent participant means with large-sample intervals from 30 per arm. These are individual intervals. Review missingness and subgroups at the planned endpoint. Inconclusive evidence cannot establish equivalence. The comparison does not automatically change the study interface.

After `python scripts/build_pilot.py`, run `python pilot/online/test_api.py`, `python pilot/online/test_step14.py` (includes Step 19 inside a disposable PostgreSQL schema) and `python pilot/online/test_onboarding.py` (Playwright and Chrome with mocked uploads).

## Step 20 · Study release and Night Rush

The public homepage offers Journey practice. Participants should open their personal invitation first. Personal study links, device checks and the Journey arm of the UI pilot have the Journey lobby, postcard breaks and private Rhythm Card. A successful study save reveals a separate Arcade link. Stopping, losing focus or failing to save never unlocks that link from the study.

[Night Rush](https://two-lane-timing-pilot.vercel.app/arcade) runs independently at `/arcade`. Use F/J or touch the two pads as bars reach the rings. Three waves of 24 beats accelerate from 100 to 120 to 150 BPM. Perfect hits within 65 ms earn 100 points, good hits within 140 ms earn 50. The streak multiplier rises every eight hits up to 4×. Sound, pause, resume and rematch are local. Losing focus pauses Arcade. The game keeps scores in memory, receives no study token from the link and blocks network connections. No Arcade data enters the study database, evaluation, model training or rollback.

**Release checks**

1. Run Pilot CI on the intended main commit. Chrome replays identical frames and keys through the staged Control and Journey pages in both block orders. It compares accepted trials, offsets, all nine timing features and predictions, including retry and omission cases. It also checks Arcade controls and outbound requests. Reproduce locally with Google Chrome, `python -m pip install playwright` and the commands in Step 19.
2. Verify a device-test link on the intended physical keyboard and display before recruiting. Check F/J alignment, delayed-frame retries, focus loss, breaks, the final receipt and report. Keep the current study UI if the device or human comparison is inconclusive.
3. Save the current Vercel deployment ID and its verified CI artifact before promoting a new one. Apply outstanding migrations and deploy the matching **pilot-release** artifact. Verify public practice, Arcade, the private dashboard and a device link. Do not issue randomized links until the review in Step 19 is complete.
4. For UI rollback, promote the previous verified deployment in the Vercel project and recheck the study entry and dashboard. Retain the additive schema. The compatible fallback is [Pilot CI 50608222632](https://github.com/Sushmoy-Nandi/Profiling-Esports-Player-Performance-with-Reinforcement-Learning-Agent/actions/runs/50608222632) at commit `c4600b5`. It reads the interface from Neon, so restoring the app alone retains the Journey assignment. Model rollback changes the forecast coefficients independently.

## Step 21 · Journey participant links

After Step 19, apply [journey.sql](online/journey.sql) in one owner transaction before publishing this build. The migration checks for an open validation round and incompatible eligible sessions. This release starts a Journey cohort without pooling eligible Control sessions. Automated checks cover scoring parity. There is no human evidence yet that the redesign improves completion or preserves the timing distribution.

- Choose **Create Journey participant link** for one private invitation per person. Reuse it for repeat visits. Participants should see **Journey study** and **Optional model improvement**. Adult study consent allows automatic upload after all 406 valid notes. The second checkbox controls model use independently. It is unchecked by default and does not affect the Rhythm Card.
- Only the first eligible, consenting play per private link contributes. Local practice, shared links, device checks, randomized UI comparison links, Arcade, rejected and withdrawn sessions stay out of the model pipeline. The dashboard shows whether the link is for training or held-out validation. Share only the private URL with the participant.
- The weekly job runs Mondays at 06:00 UTC. At least 40 eligible development participants are needed for fitting. Once a candidate is frozen, newly issued links enter a separate evaluation group. The job waits for at least 30 eligible evaluation participants, with at least 10 per order. Pending outcomes stay hidden. The existing promotion and rollback criteria still apply. An upload does not trigger an immediate model change.

## Private research dashboard

Open [Timing Lab](https://two-lane-timing-pilot.vercel.app/research) with the researcher password. Keep this password separate from invitations. Sign out when finished. The secure browser cookie expires after 30 minutes. The overview checks for completed sessions every minute while visible. It shows eligible participant counts by order and the exclusion reasons.

Search by receipt or filter the list by eligibility, order or training range. Click a receipt to inspect baseline and retest estimates, intervention forecasts, observed gains, device timing and individual responses. The summary CSV follows the list filters. Overview metrics use eligible development sessions. The trial CSV and JSON include the entire selected session, including practice and invalid trials. Keep downloaded files private and delete copies in line with the study's retention plan.

Decision agreement compares the predicted and observed best change, treating gains within 2 percentage points as tied. Overall MAE and RMSE pool the two gain errors per session. Retest differences summarize repeatability. The reference uses held-out Q-learning runs in `artifacts/metrics/rl_transfer.csv`. Simulated and human evaluation budgets differ, so interpret the comparison as descriptive.

For a new deployment, create a distinct login named `pilot_reader` and apply [reader.sql](online/reader.sql) as the database owner. Set the pooled connection for that login as `RESEARCH_DATABASE_URL` and a unique randomly generated password of at least 24 characters as `RESEARCH_PASSWORD`. Keep both in sensitive Vercel production variables. Rotating the password and redeploying invalidates prior cookies on the new deployment.

## Test a local build

Run from the repository root with the local Python project installed. The build copies an explicit list of files and checks NumPy inference against PyTorch. Keep all credentials and private links outside `build/online`.

```powershell
python -m pip install -r pilot/online/requirements.txt httpx
python scripts/build_pilot.py
python pilot/online/test_api.py
```

For a fresh database, create separate logins named `pilot_writer`, `pilot_reader` and `pilot_trainer`. Apply [schema.sql](online/schema.sql), [reader.sql](online/reader.sql), [step11.sql](online/step11.sql), [step13.sql](online/step13.sql), [model_registry.sql](online/model_registry.sql), [monitor.sql](online/monitor.sql), [engagement.sql](online/engagement.sql), [journey.sql](online/journey.sql), [common.sql](online/common.sql) and [ethics.sql](online/ethics.sql) in order as the owner. For an existing installation apply the outstanding migrations in order, in a transaction. Run [test_step11.sql](online/test_step11.sql) only in an empty disposable test database with assertions enabled, inside a transaction ending in rollback. Configure production secrets in Vercel. Use the pooled writer `DATABASE_URL`, a random `PILOT_INVITE` for legacy shared links and a separate `CRON_SECRET`. Redeploy after changing secrets. Never share the owner connection string or put secrets in client code.

## Run a device check

Open [index.html](index.html) locally in a desktop browser with a hardware keyboard. Keep the window focused. Press F for left and J for right when the dot reaches the line. The gray lead-in lasts until the lane cue appears. A device check and six practice notes precede the scored blocks. Use **Stop** to discard the session. Active blocks abort if the window loses focus.

The initial check measures 60 animation frames. The median gap must be at most 20 ms and the 57th sorted gap at most 34 ms. During a note, a gap above the larger of 25 ms or twice the median, or a preview error above that limit, marks a trial invalid and repeats it. These are engineering thresholds. Verify the display and keyboard on the intended hardware before research use. Animation-frame timestamps approximate frame presentation. They cannot measure display or keyboard latency.

## Protocol

Assign alternating orders A and B across sessions, recording the assigned order before practice. Leave the standard block first for calibration and last for repeatability.

| Block | Order A | Order B | Valid notes |
| --- | --- | --- | ---: |
| Practice | Standard | Standard | 6 |
| Baseline | Standard | Standard | 100 |
| Change 1 | Longer preview | Wider window | 100 |
| Change 2 | Wider window | Longer preview | 100 |
| Retest | Standard | Standard | 100 |

Standard uses 120 ms preview and a ±50 ms hit window. Longer preview changes only preview to 300 ms. Wider window changes only the hit window to ±75 ms. The displayed lane is always correct. The browser logs the target, displayed lane, frame timestamps for cue and beat, first eligible key and its event timestamp, frame gaps, validity and condition. It ignores repeats and keys outside cue onset through 250 ms after the beat. Missing responses count as misses. Timing errors on wrong-lane presses remain in the timing summary.

## Analyze a completed session

The browser keeps the session in memory until you download JSON. No identifiers are requested. Keep any session files private. The local `pilot/sessions/` directory is ignored by Git. From the project root with the local package and demo dependencies installed, run

```powershell
python -m esports_profiling.rl.pilot_report pilot/sessions/timing-session.json
```

The report applies the frozen 100-note timing MLP to baseline gameplay. It limits the forward model to its training ranges and computes both expected gains before scoring the intervention blocks. Observed gains subtract the first standard score. It reports the absolute forecast error for each change and absolute baseline-to-retest differences in cue reliability (percentage points) and motor SD (ms). Practice and invalid trials are excluded. The retest never updates predictions.

Treat inferred values as effective task parameters, including attention, strategy and device effects. The displayed cue is distinct from modeled internal cue reliability. A person's underlying limits are unknown. GEM summaries provide only a timing range check. Any later novice–expert comparison needs independently measured experience and an adequate sample. No third free speed–accuracy parameter is estimated.

## Classroom showcase

Before deploying the sharing feature or game filter, apply [showcase.sql](online/showcase.sql) as the database owner after the study roles exist. The writer can execute save and removal functions. Only the existing dashboard reader can query the view among the application roles. The trainer has no access. No new credentials are needed.

Sharing is off by default in [Rhythm](https://rhythm-lab-sushmoy.vercel.app/showcase) and [Penalty Shootout](https://rhythm-lab-sushmoy.vercel.app/penalty). An adult can check the box before any Showcase mode. A completed Quick Play or Human vs AI round sends the game, 20 targets, key choices, timing offsets and any AI responses. The server scores the round and estimates the profile using the model trained on simulated rhythm players. Watch AI Play submits only the simulated targets, cumulative votes and response offsets. The server looks up the Q-values and actions using the same exported table as the game, then saves them with the rewards and AI score. Each round gets a random ID, a timestamp and a consent version. Requests omit study tokens, persistent player IDs and browser credentials.

The results screen confirms the save and allows retries with the same receipt or removal while that screen is open. A new round requires a new opt-in. Cancelled and offline rounds stay local. The dashboard hides records after 30 days and the daily expiration job removes them. The endpoint accepts up to 500 new rounds per rolling day.

Sign in to [Showcase Analytics](https://rhythm-lab-sushmoy.vercel.app/research#showcase). The visible tab checks for new rounds every 10 seconds. Filter by game, mode or round ID, select a round to inspect its 20 attempts, or download the filtered summary CSV. For Watch AI Play, select an attempt to inspect the reward and the sequence of Q-values and decisions. Rounds saved before the game filter appear as Rhythm. Keep exports private and remove them when no longer needed.

[Open the showcase](https://rhythm-game-ai-sushmoy.vercel.app/showcase) on desktop or mobile. Each round takes 25 seconds after the countdown. Press F or J, or tap the pads when the note crosses a ring. Escape or loss of focus pauses the game. The page makes no study requests. For offline use, open the staged `build/online/showcase.html` directly in a browser.

- **Quick Play** scores the first tap after the lane appears. The preview is 300 ms and the hit window is ±50 ms. The profile is an exploratory estimate from a separate network. Fewer than 12 taps suppress the estimate. Predictions outside the training range show observed statistics instead. Practice tips use error counts.
- **Watch AI Play** replays fresh simulations at one third speed. The agent uses the saved Q-table for profile A, seed 7, with 65% cue reliability and log-normal motor delay (mean 100 ms, SD 12 ms). After the round, choose any note to review the votes, Q-values and selected actions.
- **Human vs AI** uses the same targets and hit window for both players. The person sees the target directly and the AI accumulates noisy evidence. This match illustrates the two strategies and cannot establish relative human ability.

To regenerate the short model after `python -m esports_profiling.rl.rollouts`, run `python scripts/train_showcase.py` and then `python scripts/build_pilot.py`. The 9-64-64-2 PyTorch network uses 20 fresh notes per run in the longer preview condition. The original split keeps each profile and its policies together. On 1,440 simulated runs from 36 held-out profiles, the cue and motor mean absolute errors were 4.91 pp and 5.54 ms. A training-median baseline gave 9.99 pp and 12.18 ms. Human accuracy is unknown. This export is independent of the 100-note research model and automated retraining.
