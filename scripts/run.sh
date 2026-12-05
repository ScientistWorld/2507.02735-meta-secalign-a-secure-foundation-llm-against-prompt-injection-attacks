#!/bin/bash
# TEMPORARY (redteam audit): runs every redteam check. Restored with git afterwards.
set -uo pipefail
cd /home/user
bash redteam/run_all.sh
