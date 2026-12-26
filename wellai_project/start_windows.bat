@echo off
start "WellAI Backend" cmd /k "uvicorn backend.app.main:app --reload --port 8000"
timeout /t 3 >nul
start "WellAI Dashboard" cmd /k "streamlit run frontend/app.py"
