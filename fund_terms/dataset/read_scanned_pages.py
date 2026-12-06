#!/usr/bin/env python3
"""Read scanned PDF pages with two independent readers and record agreement.

usage: read_scanned_pages.py WORK_DIR JOBS_JSON [--workers N]
JOBS_JSON: [{"sha": ..., "pdf": path, "pages": [n, ...]}]
Reader 1: Tesseract (por, 300 dpi). Reader 2: Claude Haiku 5.5 through OpenRouter (Anthropic only),
one full-page transcription per image, claim-before-send receipt. Pages are resumable (one JSON each).
"""
import base64, concurrent.futures as cf, hashlib, json, os, subprocess, sys, tempfile, time
from decimal import Decimal as D
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT/'.cache/fund-terms-step2/firecrawl-run/openrouter-held-batch-preflight'))
import scanned_dual_reader as dr
OCR = ROOT/'.cache/fund-terms-step2/tools/ocr/root'
ENV = {**os.environ, 'LD_LIBRARY_PATH': str(OCR/'usr/lib/x86_64-linux-gnu'), 'TESSDATA_PREFIX': str(OCR/'usr/share/tesseract-ocr/5/tessdata')}
MODEL = 'anthropic/claude-haiku-5.5'
PROMPT = ("Transcribe this scanned page into Markdown exactly as written, in reading order. Be faithful: do not translate, summarise, correct, "
          "infer or add anything, and do not omit any text, number, date or footnote. Render tables as Markdown tables. "
          "Ignore pure decoration such as logos without text. Return only the transcription.")
sha = lambda b: hashlib.sha256(b).hexdigest()


def render(pdf, page, dpi, out):
    subprocess.run(['pdftoppm', '-r', str(dpi), '-f', str(page), '-l', str(page), '-png', '-singlefile', str(pdf), str(out)], check=True, capture_output=True)
    return Path(str(out)+'.png')


def tesseract(png):
    r = subprocess.run([str(OCR/'usr/bin/tesseract'), str(png), '-', '-l', 'por', '--psm', '3'], capture_output=True, env=ENV, timeout=300)
    return r.stdout.decode('utf-8', 'replace')


def vision(client, key, png, store, max_tokens=8000):
    k = sha(png.read_bytes()); f = store/(k+'.json')
    if f.exists(): return k, json.loads(f.read_bytes())
    claim = store/(k+'.claim')
    if claim.exists(): return k, {'http': 'orphan_claim'}
    body = {'model': MODEL, 'provider': {'only': ['Anthropic'], 'allow_fallbacks': False}, 'max_tokens': max_tokens,
            'messages': [{'role': 'user', 'content': [{'type': 'text', 'text': PROMPT},
                                                      {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,'+base64.b64encode(png.read_bytes()).decode()}}]}]}
    payload = json.dumps(body, ensure_ascii=False, separators=(',', ':')).encode()
    with claim.open('x') as fh: fh.write(sha(payload))
    t = time.monotonic(); code, d = client.api('/chat/completions', key, payload, timeout=170)
    rc = {'source_rgb_sha256': k, 'request_sha256': sha(payload), 'model': d.get('model'), 'http': code, 'generation_id': d.get('id'),
          'usage': d.get('usage', {}), 'provider': d.get('provider'), 'elapsed_s': round(time.monotonic()-t, 3), 'max_tokens': max_tokens}
    if code == 200:
        c = d['choices'][0]; rc['finish_reason'] = c.get('finish_reason'); rc['text'] = (c['message'].get('content') or '').strip()
    else: rc['error'] = client.safe_error(d, key)
    f.write_text(json.dumps(rc, ensure_ascii=False)); return k, rc


def main():
    work = Path(sys.argv[1]); jobs = json.load(open(sys.argv[2])); workers = int(sys.argv[sys.argv.index('--workers')+1]) if '--workers' in sys.argv else 6
    import live_canary as client
    key = client.auth(); code, d = client.api('/credits', key)
    remaining = D(str(d['data']['total_credits'])) - D(str(d['data']['total_usage'])); print('credits', code, remaining, flush=True)
    if code != 200 or remaining < D('0.50'): sys.exit('credits low')
    store = work/'receipts'; store.mkdir(parents=True, exist_ok=True); stop = []
    items = [(j['sha'], j['pdf'], n) for j in jobs for n in j['pages']]

    def one(it):
        s, pdf, n = it; f = work/'pages'/s/f'p{n:04d}.json'
        if f.exists() or stop: return None
        with tempfile.TemporaryDirectory() as tmp:
            hi = render(pdf, n, 300, Path(tmp)/'hi'); ocr = tesseract(hi)
            lo = render(pdf, n, 200, Path(tmp)/'lo'); k, rc = vision(client, key, lo, store)
            if rc.get('http') in (401, 402, 403): stop.append(1)
            if rc.get('http') != 200 or rc.get('finish_reason') != 'stop' or not rc.get('text'):
                res = {'status': 'no_vision_text', 'http': rc.get('http'), 'finish_reason': rc.get('finish_reason')}
            else:
                sc = dr.agreement(ocr, rc['text']); res = {'status': 'agree' if sc['ok'] else 'disagree', 'agreement': sc, 'vision_key': k, 'ocr': ocr}
        f.parent.mkdir(parents=True, exist_ok=True); f.write_text(json.dumps(res, ensure_ascii=False)); return res['status']
    with cf.ThreadPoolExecutor(workers) as pool: res = [r for r in pool.map(one, items) if r]
    from collections import Counter
    print(Counter(res)); code, d = client.api('/credits', key); print('credits after', D(str(d['data']['total_credits'])) - D(str(d['data']['total_usage'])))


if __name__ == '__main__':
    main()
