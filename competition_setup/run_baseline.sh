#!/usr/bin/env bash
set -euo pipefail
source /mnt/storage/competition_setup/env.sh
bash /mnt/storage/competition_setup/check_ready.sh
cd /participant
exec bash /participant/run_all.sh /participant/input /participant/output
