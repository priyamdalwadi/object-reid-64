@echo off
cd /d "%~dp0"
python webcam_compare.py
if errorlevel 1 pause
