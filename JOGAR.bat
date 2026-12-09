@echo off
REM Alternativa ao VIDA.exe: precisa do Python instalado (python.org, marque "Add to PATH")
cd /d "%~dp0"
python -m pip install --quiet numpy pygame
python main.py visual
pause
