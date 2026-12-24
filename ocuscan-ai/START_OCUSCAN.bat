@echo off
title OcuScan AI - All-in-One Server (Web + Cloud API + Android APK)
cd /d "%~dp0"

where node >nul 2>nul
if %errorlevel% neq 0 (
    echo [ERROR] Node.js belum terpasang di laptop ini!
    echo Download Node.js LTS dari: https://nodejs.org/
    pause
    exit /b 1
)

if not exist "node_modules" (
    echo [1/2] Menginstal dependensi pertama kali...
    call npm.cmd install
)

echo [2/2] Menjalankan OcuScan AI All-in-One Server (Web Dashboard + Cloud API + APK Host)...
start "" http://localhost:3000/
node scripts/start_all.js
pause
