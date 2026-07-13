"""Step 0 gate: print the planted-hard courses' TRUE difficulty ranks."""
import json, sys
from pathlib import Path
root = Path(__file__).resolve().parents[1]
truth = json.loads((root / "data/fixtures/planted_hard/truth.json").read_text())
diff = {c: -(truth["dept_effects"][truth["course_dept"][c]] + e)
        for c, e in truth["course_effects"].items()}
ranked = sorted(diff, key=diff.get, reverse=True)
n = len(ranked)
print(f"{n} courses; top decile = top {max(1, int(n*0.10))}")
for c in ["CHEM 232", "MATH 447"]:
    r = ranked.index(c) + 1
    print(f"{c}: true difficulty {diff[c]:+.3f}, rank {r}/{n}")
    assert r <= max(1, int(n * 0.10)), f"{c} not in top decile"
print("top 5 by true difficulty:", [(c, round(diff[c],3)) for c in ranked[:5]])
