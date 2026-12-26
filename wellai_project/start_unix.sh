#!/usr/bin/env bash
set -e
uvicorn backend.app.main:app --reload --port 8000 &
BACKEND_PID=$!
sleep 3
streamlit run frontend/app.py
kill $BACKEND_PID 2>/dev/null || true
