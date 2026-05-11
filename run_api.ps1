$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
.\.venv\Scripts\python.exe -m uvicorn api:app --host 0.0.0.0 --port 8000 *> api.log
