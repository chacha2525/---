# Backend launcher (PowerShell)
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $here

$python = "C:\Users\user\AppData\Local\Programs\Python\Python313\python.exe"
if (-not (Test-Path $python)) { $python = "python" }

$useVenv = $false
if (Test-Path ".venv\Scripts\python.exe") {
    $pipTest = & .\.venv\Scripts\python.exe -m pip --version 2>&1
    if ($LASTEXITCODE -eq 0) { $useVenv = $true }
}

if ($useVenv) {
    $py = ".\.venv\Scripts\python.exe"
    & .\.venv\Scripts\pip.exe install -r requirements.txt -q
} else {
    Write-Host "venv 없음/깨짐 → 시스템 Python 사용"
    $py = $python
    & $py -m pip install --user -r requirements.txt -q
}

if (
    (-not (Test-Path "models\complexity_mlp.joblib")) -or
    (-not (Test-Path "models\.feature_dim")) -or
    ((Get-Content "models\.feature_dim" -ErrorAction SilentlyContinue) -ne "22")
) {
    if (Test-Path "models\complexity_mlp.joblib") {
        Remove-Item "models\complexity_mlp.joblib" -Force
    }
    Write-Host "샘플 데이터 생성 + MLP 학습 (SBERT 22차원 feature)..."
    & $py scripts\generate_sample_data.py
    & $py scripts\train.py
    Set-Content "models\.feature_dim" "22"
}

& $py -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
