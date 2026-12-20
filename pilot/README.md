# Local timing pilot

This is a prototype for device checks and a future study. No participant study has been run. Before collecting any participant data, follow the applicable institutional review and consent process, including a plan for storage, access and deletion. The public Streamlit app reads only synthetic results.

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
