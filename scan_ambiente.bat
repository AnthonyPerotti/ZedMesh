@echo off
cd /d "%~dp0"
chcp 65001 >nul
python -m zedmesh scan --preset ambiente %*
pause
