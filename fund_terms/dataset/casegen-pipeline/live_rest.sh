#!/bin/bash
cd /home/mlemes/Projects/hackathons/fund-casegen-build
set -a; . /home/mlemes/Projects/hackathons/whitecircle-post-training-2026/.cache/fund-terms-step2/secrets/openrouter.env; set +a
python3 -m casegen.run_generation --only out/live_rest.txt --concurrency 64 >> out/full.log 2>&1
python3 -m casegen.validate >> out/live.log 2>&1
python3 -m casegen.run_generation --only out/live_rest.txt --retry-rejected --concurrency 64 >> out/full.log 2>&1
python3 -m casegen.batch collect >> out/live.log 2>&1
python3 -m casegen.validate >> out/live.log 2>&1
python3 -m casegen.assemble >> out/live.log 2>&1
echo "$(date -u +%FT%TZ) LIVE DONE" >> out/live.log
