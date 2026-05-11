# ML Flutter App

Flutter client for the ML FastAPI service.

## Run API first

From the parent project folder:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_api.ps1
```

## Run Flutter

```powershell
cd ml_flutter_app
powershell -ExecutionPolicy Bypass -File .\run_flutter_android.ps1
```

API URL rules:

- Android emulator: `http://10.0.2.2:8000`
- Real phone on same Wi-Fi: `http://YOUR_PC_IP:8000`
- Windows desktop app: `http://localhost:8000`
