#!/bin/bash
# Uygulamayı başlatır: Python tahmin API'si (ai/, port 8000) + Next.js arayüzü (client/, port 3000).
# Kullanım: bash start_app.sh   →  tarayıcıda http://localhost:3000
cd "$(dirname "$0")"
[ -d client/node_modules ] || (cd client && npm install)
(cd ai && ../.venv/bin/uvicorn api.server:app --port 8000 > logs/api.log 2>&1) &
API_PID=$!
trap "pkill -P $API_PID 2>/dev/null; kill $API_PID 2>/dev/null" EXIT
echo "API başlatıldı. Arayüz: http://localhost:3000"
cd client && npm run dev
