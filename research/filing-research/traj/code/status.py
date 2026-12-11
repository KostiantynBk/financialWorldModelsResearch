"""Progress over all reading outputs (run from traj base dir): python -I code/status.py [events_model]"""
import glob, re, subprocess, sys
model = sys.argv[1] if len(sys.argv) > 1 else None
def run(kind, pack, prefix):
    out = subprocess.run([sys.executable, "-I", "code/validate.py", kind, pack, prefix], capture_output=True, text=True, encoding="utf-8").stdout.strip().splitlines()
    return out[-1] if out else "?"
for kind, pat, pre in [("profiles", "packs/profiles_*.txt", "out/profiles/profiles_")] + ([("events", "packs/events_*.txt", f"out/events/{model}_")] if model else []):
    tot = [0, 0, 0, 0]
    for p in sorted(glob.glob(pat)):
        nn = re.search(r"_(\d+)\.txt$", p).group(1)
        line = run(kind, p, pre + nn)
        m = re.search(r"expected (\d+) done (\d+) missing (\d+) errors (\d+)", line)
        if m:
            v = list(map(int, m.groups())); tot = [a + b for a, b in zip(tot, v)]
            if v[2] or v[3]:
                print(f"  {kind} {nn}: done {v[1]}/{v[0]} errors {v[3]}")
        else:
            print(f"  {kind} {nn}: {line}")
    print(f"{kind}: expected {tot[0]} done {tot[1]} missing {tot[2]} errors {tot[3]}")
