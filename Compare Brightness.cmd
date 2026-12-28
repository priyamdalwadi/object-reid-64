@echo off
cd /d "%~dp0"
python webcam_compare.py --guard
if errorlevel 1 pause
