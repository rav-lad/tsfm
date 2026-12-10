"""Cycle 13 arm V: the visibility option must leave B's and M's training streams bit-identical.
    python scripts/check_compat_c13V.py write   # before the code change -> reference hashes
    python scripts/check_compat_c13V.py check   # after -> compare (prints True/False per stream)
"""
import hashlib, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tsfm.data.config import load_config  # noqa: E402
from tsfm.data.dataset import SyntheticEpisodeSource  # noqa: E402
REF = ROOT / "reports/research/13_calendar_diagnostic/compat_V_ref.json"


def h(cfg, n=600, fam="calendar_seasonal"):
    src = SyntheticEpisodeSource(load_config(ROOT / "configs" / cfg), split="train")
    d = hashlib.sha256()
    for i in range(n):
        e = src.episode(20_000_000 + i, family=fam)
        d.update(e.values.tobytes()); d.update(str(e.context_length).encode())
    for i in range(300):  # unconstrained stream (all families)
        d.update(src.episode(i).values.tobytes())
    return d.hexdigest()


if __name__ == "__main__":
    cur = {c: h(c) for c in ("train_c10_cal25.yaml", "train_c13_M.yaml")}
    if sys.argv[1] == "write":
        REF.write_text(json.dumps(cur, indent=1)); print(cur)
    else:
        ref = json.loads(REF.read_text())
        for c in cur:
            print(c, "identical to the pre-change reference:", cur[c] == ref[c])
