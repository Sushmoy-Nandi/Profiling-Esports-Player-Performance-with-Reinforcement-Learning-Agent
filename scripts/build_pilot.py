"""Stage the game, gated dashboard and frozen 100-note estimator for Vercel."""
import csv
from html import escape
import json
from pathlib import Path
from shutil import copyfile
from zipfile import ZipFile, ZipInfo

import numpy as np
import torch

from esports_profiling.evaluate import predict
from esports_profiling.rl.infer import CHECKPOINT
from esports_profiling.rl.pilot_report import estimate

out = Path("build/online")
package = Path("esports_profiling/rl")
(out / package).mkdir(parents=True, exist_ok=True)
(out / "verified.json").unlink(missing_ok=True)
copyfile("src/esports_profiling/__init__.py", out / "esports_profiling/__init__.py")
(out / ".python-version").write_text("3.12\n", encoding="ascii")
for name in ("env.py", "oracle.py", "telemetry.py", "adapt.py", "validate_adaptation.py", "pilot_report.py", "__init__.py"):
    copyfile("src" / package / name, out / package / name)
(out / "scripts").mkdir(exist_ok=True)
(out / "scripts/__init__.py").touch()
for script in ("train_adaptation.py", "validate_adaptation.py"):
    copyfile(Path("scripts") / script, out / "scripts" / script)
for path in ("pilot/online/main.py", "pilot/online/retrain.py", "pilot/online/requirements.txt", "pilot/online/vercel.json",
             "pilot/online/research.py", "pilot/online/research.html", "pilot/online/login.html",
             "configs/rl.toml", "pilot/index.html", "pilot/arcade.html"):
    copyfile(path, out / Path(path).name)

# The browser and the independent showcase scorer use identical short-session weights.
with open("artifacts/checkpoints/rl_policies.csv", encoding="utf-8") as file:
    agent = [row for row in csv.DictReader(file) if row["profile"] == "A"
             and row["seed"] == "7" and row["window_ms"] == "50"]
q = {f"{r['remaining_ms']},{r['evidence']}": [float(r["q_" + a]) for a in ("wait", "left", "right")]
     for r in agent}
assert "300,1" in q and "300,-1" in q
policy = json.dumps(q)
(out / "showcase_policy.json").write_text(policy, encoding="utf-8")
showcase = Path("pilot/showcase.html").read_text(encoding="utf-8")
network = Path("pilot/showcase_model.json").read_text()
copyfile("pilot/showcase_model.json", out / "showcase_model.json")
showcase = showcase.replace("@Q_TABLE@", policy).replace("@NETWORK@", network)
for route, game, title in (("showcase", "rhythm", "Rhythm Game AI"),
                           ("penalty", "penalty", "Penalty Shootout")):
    (out / f"{route}.html").write_text(
        showcase.replace("@GAME@", game).replace("@TITLE@", title), encoding="utf-8")

# The public pages and the review copies use the same bilingual text.
template = Path("pilot/online/ethics.html").read_text(encoding="utf-8")
for route, document in (("research-information", "participant_information"),
                        ("consent", "informed_consent"), ("privacy", "privacy_notice")):
    source = Path("docs/ethics", document + ".md").read_text(encoding="utf-8")
    _, english, bangla = source.split("\n## ")
    page = template.replace("@route@", route)
    for lang, section in (("en", english), ("bn", bangla)):
        paragraphs = []
        for line in section.splitlines()[1:]:
            if line.strip():
                tag = "h2" if line.startswith("### ") else "p"
                paragraphs.append(f"<{tag}>{escape(line.removeprefix('### '))}</{tag}>")
        page = page.replace(f"@{lang}@", "\n".join(paragraphs))
    (out / (route + ".html")).write_text(page, encoding="utf-8")

with open("artifacts/metrics/rl_transfer.csv", encoding="utf-8") as file:
    runs = [r for r in csv.DictReader(file) if r["player"] == "q" and r["method"] == "timing"]
errors = np.array([[float(r[k + "_mae_pp"]) for k in ("preview", "wide")] for r in runs])
benchmark = dict(profiles=len({r["profile"] for r in runs}), runs=len(runs),
                 accuracy=np.mean([float(r["agreement_pct"]) for r in runs]),
                 preview=errors[:, 0].mean(), wide=errors[:, 1].mean(),
                 mae=errors.mean(), rmse=np.sqrt(np.mean(errors ** 2)))
(out / "benchmark.json").write_text(json.dumps(benchmark), encoding="utf-8")

model = torch.load(CHECKPOINT, weights_only=True, map_location="cpu")["models"]["100_timing"]
weights = {k: model[k].numpy() for k in ("x_mean", "x_scale", "y_mean", "y_scale")}
weights.update({k: v.numpy() for k, v in model["state"].items()})
# Preserve the original Windows NPZ hash when CI builds the same weights on Linux.
with ZipFile(out / "weights.npz", "w") as archive:
    for key, array in weights.items():
        entry = ZipInfo(key + ".npy")
        entry.create_system = 0
        with archive.open(entry, "w", force_zip64=True) as stream:
            np.lib.format.write_array(stream, array, allow_pickle=False)
x = torch.randn((256, 9), generator=torch.Generator().manual_seed(42)) * model["x_scale"] + model["x_mean"]
np.testing.assert_allclose(estimate(x.numpy(), model), predict(x, model), atol=0.0001)
print("Staged build/online. 256 predictions matched PyTorch.")
