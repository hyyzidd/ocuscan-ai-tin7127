@echo off
title OcuScan AI - Desktop Clinical Diagnostic CLI
cd /d "%~dp0"

where node >nul 2>nul
if %errorlevel% neq 0 (
    echo [ERROR] Node.js belum terpasang di laptop ini!
    echo Silakan download dan install Node.js LTS dari: https://nodejs.org/
    pause
    exit /b 1
)

if not exist "node_modules" (
    echo [1/2] Menginstal dependensi pertama kali ^(butuh koneksi internet^)...
    call npm.cmd install
    if %errorlevel% neq 0 (
        echo [ERROR] Gagal menjalankan npm install. Pastikan koneksi internet aktif.
        pause
        exit /b 1
    )
)

echo [2/2] Menjalankan OcuScan AI Desktop Clinical Diagnostic CLI...
node src/desktop/cli.js
pause
