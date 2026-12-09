@echo off
cd /d "%~dp0"
chcp 65001 >nul
rem Arraste um arquivo .ply/.obj/.stl (ou a pasta de um scan) para cima deste arquivo.
python -m zedmesh process %*
pause
