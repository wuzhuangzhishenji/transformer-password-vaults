$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) { throw 'uv is required to install the environment.' }
& uv python install 3.10
if ($LASTEXITCODE -ne 0) { throw 'Python installation failed.' }
if (-not (Test-Path -LiteralPath '.venv\Scripts\python.exe')) {
    & uv venv .venv --python 3.10
    if ($LASTEXITCODE -ne 0) { throw 'Environment creation failed.' }
}
& uv pip install --python '.venv\Scripts\python.exe' 'torch==2.3.0' --index-url https://download.pytorch.org/whl/cu118
if ($LASTEXITCODE -ne 0) { throw 'CUDA PyTorch installation failed.' }
& uv pip install --python '.venv\Scripts\python.exe' -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
& '.\.venv\Scripts\python.exe' -c "import torch; print(torch.__version__); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA NOT AVAILABLE'); assert torch.cuda.is_available(), 'GPU is unavailable'"
if ($LASTEXITCODE -ne 0) { throw 'The CUDA check failed.' }
& uv pip freeze --python '.venv\Scripts\python.exe' | Set-Content -LiteralPath requirements-gpu.lock.txt -Encoding utf8
Write-Output 'Ready. Run .\run_local.ps1 in a separate PowerShell window.'
