@echo off
cd /d "%~dp0"
python webcam_paired.py
if errorlevel 1 pause
