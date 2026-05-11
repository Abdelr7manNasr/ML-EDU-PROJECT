$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$env:APPDATA = Join-Path $PSScriptRoot ".appdata"
$env:LOCALAPPDATA = Join-Path $PSScriptRoot ".localappdata"
$env:PUB_CACHE = Join-Path $PSScriptRoot ".pub-cache"
New-Item -ItemType Directory -Force $env:APPDATA, $env:LOCALAPPDATA, $env:PUB_CACHE | Out-Null
flutter pub get
flutter run
