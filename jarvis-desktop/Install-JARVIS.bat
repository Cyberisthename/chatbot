@echo off
title Install JARVIS
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0Install-JARVIS.ps1"
if errorlevel 1 (
  echo Install failed.
  pause
)
