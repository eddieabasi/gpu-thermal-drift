#!/usr/bin/env bash
# Decode text-safe base64 payloads into chart PNGs and gpu_metrics.jsonl.gz.
# Used by .github/workflows/materialize-binaries.yml and for local rebuilds.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
mkdir -p charts results/pod/telemetry

shopt -s nullglob
for f in artifacts/binaries/*.png.b64; do
  dest="charts/$(basename "${f%.b64}")"
  base64 -d "$f" > "$dest"
  python3 -c "from pathlib import Path; import sys; p=Path(sys.argv[1]); assert p.read_bytes()[:8]==b'\x89PNG\r\n\x1a\n', p; print('ok', p, p.stat().st_size)" "$dest"
done

manifest=artifacts/binaries/gpu_metrics.jsonl.gz.b64.manifest
if [[ -f "$manifest" ]]; then
  tmp=$(mktemp)
  while IFS= read -r part; do
    [[ -n "$part" ]] || continue
    tr -d '\n' < "artifacts/binaries/$part" >> "$tmp"
  done < "$manifest"
  base64 -d "$tmp" > results/pod/telemetry/gpu_metrics.jsonl.gz
  rm -f "$tmp"
  python3 -c "
import gzip, pathlib
p = pathlib.Path('results/pod/telemetry/gpu_metrics.jsonl.gz')
with gzip.open(p, 'rb') as f:
    chunk = f.read(64)
assert chunk, 'empty or invalid gzip'
print('ok', p, p.stat().st_size)
"
fi
