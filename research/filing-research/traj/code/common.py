"""Shared paths and SEC access for the trajectory pilot (PROTOCOL-TRAJ.md).

Reuses the collect_ext SEC client (cache, throttle, bounded retries) but logs requests to traj/out/requests.jsonl.
The declared User-Agent is used only if SEC_UA_DECLARED is set at run time (requires Constantin's per-run approval).
"""
import json, sys, pathlib, datetime as dt
TRAJ = pathlib.Path(__file__).resolve().parent.parent
EXT = TRAJ.parent / "collect_ext"
sys.path.insert(0, str(EXT / "code"))
import sec_client as sc          # noqa: E402
sc.OUT = TRAJ / "out"            # request log for this run
import filings as fl             # noqa: E402
OUT = TRAJ / "out"
OUT.mkdir(exist_ok=True)

def register():
    return json.load(open(EXT / "out" / "register_combined.json", encoding="utf-8"))["cases"]

def add(d, n):
    return (dt.date.fromisoformat(d) + dt.timedelta(days=n)).isoformat()

def days(a, b):
    return (dt.date.fromisoformat(b) - dt.date.fromisoformat(a)).days
