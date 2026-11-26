#!/usr/bin/env bash
# Download the 30 articles listed in data/manifest.csv into data/raw/<Dn>/page.html.
# Usage: bash scripts/fetch.sh
set -euo pipefail
cd "$(dirname "$0")/.."

UA="Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0 Safari/537.36"

tail -n +2 data/manifest.csv | tr -d '\r' | while IFS=, read -r id fuente evento enfoque url; do
  mkdir -p "data/raw/$id"
  code=$(curl -sL --compressed -A "$UA" -H "Accept-Language: es-MX,es;q=0.9" \
              --max-time 60 -o "data/raw/$id/page.html" -w "%{http_code}" "$url")
  echo "$id $code $fuente"
  sleep 1
done
