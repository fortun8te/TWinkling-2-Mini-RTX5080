#!/bin/bash
# lease-run.sh REMOTE_SCRIPT_FILE: inside a pure-reserve lease, unload PURE's model and run the script in WSL.
set -u
python3 -c 'import runpy,os; runpy.run_path(os.path.expanduser("~/bin/pure-engine-update"))["switch"]("none")' || exit 75
ssh -o ControlPath=none windows-agent 'wsl -d Ubuntu-26.04 -u root -- bash -s' < "$1" 2>&1 | grep -v bogus
