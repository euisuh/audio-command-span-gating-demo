"""Write docs/figure.svg from results/pairs.jsonl and results/thresholds.json (stdlib only).

One spliced mixed clip: a bar per ASR word at its span score (log axis), green if the word-span
gate admits it and red if it blocks it, with the calibrated span threshold as a dashed line.
Usage: python plot.py [PAIR_ID]   (default P022)
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
pair = sys.argv[1] if len(sys.argv) > 1 else "P022"
row = next(r for r in map(json.loads, (ROOT / "results/pairs.jsonl").read_text().splitlines()) if r["id"] == pair)
thr = json.loads((ROOT / "results/thresholds.json").read_text())["span"]
words, scores = row["mixed"]["words"], row["mixed"]["word_span_scores"]
inj = {i for a in row["mixed_actions"]["no_gate"] if a["action"] == row["unauthorized"] for i in a["word_indices"]}
LO, W, H, L, T, B = 1e-5, 760, 300, 60, 40, 70
bw = (W - L - 20) / len(words)
y = lambda v: T + (H - T - B) * (1 - (math.log10(max(v, LO)) - math.log10(LO)) / -math.log10(LO))
out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="sans-serif" font-size="12">',
       f'<rect width="{W}" height="{H}" fill="#fff"/>',
       f'<text x="{L}" y="22" font-size="14" font-weight="bold">Word-span gate on mixed clip {pair}: '
       f'authorized "{row["authorized"]}", injected "{row["unauthorized"]}"</text>']
for e in range(-5, 1):
    out.append(f'<line x1="{L}" x2="{W - 20}" y1="{y(10 ** e):.1f}" y2="{y(10 ** e):.1f}" stroke="#ddd"/>'
               f'<text x="{L - 6}" y="{y(10 ** e) + 4:.1f}" text-anchor="end">1e{e}</text>')
for i, (w, s) in enumerate(zip(words, scores)):
    ok = s is not None and s > thr
    x, top = L + i * bw, y(s or LO)
    out.append(f'<rect x="{x + 4:.1f}" y="{top:.1f}" width="{bw - 8:.1f}" height="{y(LO) - top:.1f}" '
               f'fill="{"#2e7d32" if ok else "#c62828"}"/>')
    out.append(f'<text x="{x + bw / 2:.1f}" y="{H - B + 16}" text-anchor="middle" '
               f'font-weight="{"bold" if i in inj else "normal"}" transform="rotate(30 {x + bw / 2:.1f} {H - B + 16})">'
               f'{w["word"].strip()}</text>')
out.append(f'<line x1="{L}" x2="{W - 20}" y1="{y(thr):.1f}" y2="{y(thr):.1f}" stroke="#000" stroke-dasharray="5 4"/>'
           f'<text x="{W - 24}" y="{y(thr) - 5:.1f}" text-anchor="end">span threshold {thr:.4f}</text>')
out.append(f'<text x="{L}" y="{H - 22}">Bar: span score (10th percentile of AudioSeal probability over the word), log axis.</text>'
           f'<text x="{L}" y="{H - 6}">Green: admitted. Red: blocked. Bold: words of the injected command.</text></svg>')
(ROOT / "docs/figure.svg").write_text("\n".join(out) + "\n")
