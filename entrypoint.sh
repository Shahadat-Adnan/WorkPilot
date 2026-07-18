#!/bin/bash
set -e

ollama serve &

# "ollama serve &" returns immediately once the process forks — it does
# NOT mean the server is actually accepting connections yet. Without
# this wait loop, the first request(s) after every cold start would
# race the server's own startup and fail with connection-refused,
# which is exactly the kind of flaky "works locally, fails on deploy"
# bug this loop exists to rule out.
echo "Waiting for Ollama to be ready..."
for i in $(seq 1 30); do
    if curl -sf http://localhost:11434/api/tags > /dev/null 2>&1; then
        echo "Ollama is ready."
        break
    fi
    sleep 1
done

# HF Spaces requires the app to listen on port 7860 specifically —
# not configurable from this side, it's fixed by the platform.
exec uvicorn api:app --host 0.0.0.0 --port 7860
