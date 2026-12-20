"""Fetch the pinned GEM single-participant run summaries."""

from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

URL = (
    "https://raw.githubusercontent.com/janatalab/GEM-Experiments-POC/"
    "479205607a3b0526c129afac0521347404154114/Data/one_all.csv"
)
SHA256 = "3368233291859645634a1b25fadd187fe80563ad333fd4ad5f77ec241873056e"
DESTINATION = Path(__file__).resolve().parents[1] / "data" / "raw" / "one_all.csv"


def main():
    if DESTINATION.exists():
        if sha256(DESTINATION.read_bytes()).hexdigest() != SHA256:
            raise ValueError(f"Unexpected local data. Move {DESTINATION} before retrying.")
        print(f"Verified {DESTINATION}")
        return

    with urlopen(URL, timeout=30) as response:
        data = response.read()
    if sha256(data).hexdigest() != SHA256:
        raise ValueError("GEM download failed the SHA-256 check.")

    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=DESTINATION.parent, delete=False) as temp:
        path = Path(temp.name)
        temp.write(data)
    path.replace(DESTINATION)
    print(f"Saved {DESTINATION}")


if __name__ == "__main__":
    main()
