#!/bin/bash
# Poll batches, validate, one retry batch for rejected responses, then assemble.
cd /home/mlemes/Projects/hackathons/fund-casegen-build
set -a; . /home/mlemes/Projects/hackathons/whitecircle-post-training-2026/.cache/fund-terms-step2/secrets/openrouter.env; set +a
python3 -m casegen.batch wait --interval 600 >> out/batch.log 2>&1
python3 -m casegen.validate >> out/batch.log 2>&1
python3 -m casegen.batch submit --only out/batch_all.txt --retry-rejected >> out/batch.log 2>&1
python3 -m casegen.batch wait --interval 600 >> out/batch.log 2>&1
python3 -m casegen.validate >> out/batch.log 2>&1
python3 -m casegen.assemble >> out/batch.log 2>&1
echo "$(date -u +%FT%TZ) BATCH DONE" >> out/batch.log
