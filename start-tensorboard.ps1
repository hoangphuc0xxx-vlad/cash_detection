param(
    [string]$Name = 'banknotes_occlusion_v2',
    [int]$Port = 6007
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$pythonPath = Join-Path $PSScriptRoot '.train-venv\Scripts\python.exe'
$runDir = Join-Path $PSScriptRoot "runs\retrain\$Name"
if (-not (Test-Path -LiteralPath $runDir)) { throw "Training run not found: $runDir" }
$env:PYTHONUTF8 = '1'
$address = "http://127.0.0.1:$Port"
try {
    $tags = Invoke-RestMethod -Uri "$address/data/plugin/scalars/tags" -TimeoutSec 3
    if ($tags.'.'.PSObject.Properties.Name -contains 'metrics/mAP50(B)') {
        Write-Host "TensorBoard is already running at $address" -ForegroundColor Green
        Write-Host 'The training metrics are available; open the address in your browser.'
        return
    }
    throw "Port $Port already serves a different TensorBoard run. Use -Port 6008."
} catch [System.Net.WebException] {
    # No TensorBoard endpoint responded; try to start this run below.
}
Write-Host "Open http://127.0.0.1:$Port"
Write-Host 'This terminal syncs each finished epoch and serves TensorBoard. Ctrl+C stops the viewer.'
$sync = Start-Process -FilePath $pythonPath -ArgumentList @('-u','scripts/sync_tensorboard.py','--name',$Name) -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -PassThru
try {
    & $pythonPath -m tensorboard.main --logdir (Join-Path $runDir 'tensorboard') --host 127.0.0.1 --port $Port
} finally {
    Stop-Process -Id $sync.Id -ErrorAction SilentlyContinue
}
