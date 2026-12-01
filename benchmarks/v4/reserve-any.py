#!/usr/bin/env python3
"""pure-reserve, also when no model is loaded (then nothing is restored afterwards). Same lease file and stop rules."""
import os, runpy, subprocess, sys, time
from pathlib import Path
L = runpy.run_path(str(Path.home() / "bin/pure-reserve"))
args = sys.argv[1:]
minutes = float(args[args.index("--minutes") + 1]) if "--minutes" in args else 60
cmd = args[args.index("--") + 1:]
before = L["status"]()
if before.get("loaded_model"):
    sys.exit(subprocess.call([str(Path.home() / "bin/pure-reserve"), "--owner", "TWinkling v4 bench", "--minutes", str(minutes), "--quiet", "120", "--"] + cmd))
reason = L["busy_reason"]({**before, "loaded": "none-for-check"}, 120)
if reason:
    print("not starting:", reason); sys.exit(75)
token = L["claim"]("TWinkling v4 bench", minutes)
if not token:
    print("someone else holds the card"); sys.exit(75)
code = 75
try:
    p = subprocess.Popen(cmd, env={**os.environ, "PURE_RESERVATION": token}, start_new_session=True)
    deadline = time.time() + minutes * 60
    while p.poll() is None:
        st = L["reservation_state"](L["status"](), token)
        if st in ("lost", "waiting") or time.time() > deadline:
            print("stopping:", st or "time"); L["stop"](p); break
        time.sleep(2)
    else:
        code = p.returncode
finally:
    L["release_claim"](token)
sys.exit(code)
