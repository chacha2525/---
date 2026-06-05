# Frontend dev server launcher
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $here

if (-not (Test-Path "node_modules\vite\bin\vite.js")) {
    Write-Host "Installing dependencies..."
    npm install
    if ($IsWindows -or $env:OS -match "Windows") {
        npm install @rollup/rollup-win32-x64-msvc --save-optional --no-fund --no-audit
    }
}

npm run dev -- --host 127.0.0.1 --port 5173
