#!/bin/bash
# Wait until the OpenAI project accepts requests again, then finish generation,
# retry validator rejections once, validate and assemble. Never prints the key.
cd /home/mlemes/Projects/hackathons/fund-casegen-build
set -a; . /home/mlemes/Projects/hackathons/whitecircle-post-training-2026/.cache/fund-terms-step2/secrets/openrouter.env; set +a
while true; do
  code=$(curl -s -o /dev/null -w "%{http_code}" https://openrouter.ai/api/v1/chat/completions -H "Authorization: Bearer $OPENROUTER_API_KEY" -H "Content-Type: application/json" -d '{"model":"openai/gpt-6-luna","provider":{"only":["OpenAI"],"allow_fallbacks":false},"max_tokens":16,"messages":[{"role":"user","content":"ok"}]}')
  echo "$(date -u +%FT%TZ) probe $code" >> out/resume.log
  [ "$code" = "200" ] && break
  sleep 600
done
echo "$(date -u +%FT%TZ) limit lifted, generating" >> out/resume.log
python3 -m casegen.run_generation --only out/generate_list.txt --concurrency 12 >> out/full.log 2>&1
python3 -m casegen.validate >> out/resume.log 2>&1
python3 -m casegen.run_generation --only out/generate_list.txt --retry-rejected --concurrency 12 >> out/full.log 2>&1
python3 -m casegen.validate >> out/resume.log 2>&1
python3 -m casegen.assemble >> out/resume.log 2>&1
echo "$(date -u +%FT%TZ) DONE" >> out/resume.log
