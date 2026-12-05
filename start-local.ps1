param([ValidateSet('New', 'Old')][string]$Model = 'New')
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$pythonPath = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) {
    throw 'Missing .venv. Create a Python environment and install requirements.txt first.'
}
$env:RENDER_ONLY = '0'
$env:YOLO_DEVICE = '0'
$env:YOLO_BACKEND = 'onnx'
$env:YOLO_MODEL_PATH = if ($Model -eq 'New') {
    Join-Path $PSScriptRoot 'models\best_occlusion_v2.onnx'
} else {
    Join-Path $PSScriptRoot 'models\best.onnx'
}
if (-not (Test-Path -LiteralPath $env:YOLO_MODEL_PATH)) {
    throw "Model weights not found: $env:YOLO_MODEL_PATH"
}
$env:PYTHONUTF8 = '1'
$env:YOLO_CONFIG_DIR = Join-Path $PSScriptRoot '.tools\ultralytics'
Write-Host "Model: $Model ($env:YOLO_MODEL_PATH)"
Write-Host 'Open http://127.0.0.1:8001 (Ctrl+C to stop)'
& $pythonPath -m uvicorn app.main:app --host 127.0.0.1 --port 8001
