#!/usr/bin/env bash
# Live demo of /explain. Needs the stack up and the trainer run once (see README).
set -euo pipefail
API=${API:-http://localhost:8000}
D='{"MedInc":8.33,"HouseAge":41,"AveRooms":6.98,"AveBedrms":1.02,"Population":322,"AveOccup":2.56,"Latitude":37.88,"Longitude":-122.23}'
pp() { python3 -m json.tool; }

echo "== health";               curl -s "$API/health" | pp
echo "== prediction";           curl -s -X POST "$API/predict" -H 'content-type: application/json' -d "$D" | pp
echo "== SHAP (default)";       curl -s -X POST "$API/explain" -H 'content-type: application/json' -d "$D" | pp
echo "== LIME, seed 0";         curl -s -X POST "$API/explain?method=lime&seed=0" -H 'content-type: application/json' -d "$D" | pp
echo "== LIME top-3 over 5 seeds (stability)"
for s in 0 1 2 3 4; do
  curl -s -X POST "$API/explain?method=lime&seed=$s" -H 'content-type: application/json' -d "$D" \
    | python3 -c "import json,sys; b=json.load(sys.stdin); print('seed $s:', b['top3'], f\"{b['compute_ms']:.0f} ms\")"
done
