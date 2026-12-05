param(
    [int]$Epochs = 60,
    [int]$Batch = 4,
    [int]$Workers = 2,
    [string]$Name = 'banknotes_occlusion_v2'
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONUTF8 = '1'
$env:YOLO_CONFIG_DIR = Join-Path $PSScriptRoot '.tools\ultralytics'
& '.\.train-venv\Scripts\python.exe' -u scripts/train_banknotes.py --epochs $Epochs --batch $Batch --workers $Workers --name $Name
exit $LASTEXITCODE
