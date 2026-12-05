param(
    [string]$Name = 'banknotes_occlusion_v2',
    [int]$IntervalSeconds = 10,
    [switch]$Once
)

$ErrorActionPreference = 'Stop'
$runDir = Join-Path $PSScriptRoot "runs\retrain\$Name"
$statusFile = Join-Path $runDir 'job-status.json'
$resultsFile = Join-Path $runDir 'results.csv'

if ($IntervalSeconds -lt 1) {
    throw 'IntervalSeconds must be at least 1.'
}

do {
    if (-not $Once) { Clear-Host }
    Write-Host "Run: $Name" -ForegroundColor Cyan
    Write-Host "Updated: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"

    if (-not (Test-Path -LiteralPath $statusFile)) {
        Write-Host 'Waiting for job-status.json...' -ForegroundColor Yellow
    } else {
        try {
            $status = Get-Content -LiteralPath $statusFile -Raw -Encoding UTF8 | ConvertFrom-Json
            $epoch = if ($null -ne $status.epoch) { [int]$status.epoch } else { 0 }
            $batch = if ($null -ne $status.batch) { [int]$status.batch } else { 0 }
            $totalBatches = if ($null -ne $status.batches_per_epoch) { [int]$status.batches_per_epoch } else { 0 }
            Write-Host "State: $($status.state) | GPU: $($status.gpu)"
            if ($epoch -gt 0) {
                if ($totalBatches -gt 0) {
                    $percent = [math]::Round(100 * $batch / $totalBatches, 1)
                    Write-Host "Epoch: $epoch | Batch: $batch/$totalBatches ($percent`%)"
                } else {
                    Write-Host "Epoch: $epoch"
                }
            }
            if ($status.error) { Write-Host "Error: $($status.error)" -ForegroundColor Red }
        } catch {
            Write-Host 'Status file is being updated; retrying...' -ForegroundColor Yellow
        }
    }

    if (Test-Path -LiteralPath $resultsFile) {
        try {
            $rows = @(Import-Csv -LiteralPath $resultsFile)
            if ($rows.Count -gt 0) {
                $last = $rows[-1]
                $best = $rows | Sort-Object { [double]($_.'metrics/mAP50-95(B)') } -Descending | Select-Object -First 1
                Write-Host ('Validation last epoch {0}: P={1} R={2} mAP50={3} mAP50-95={4}' -f
                    $last.epoch, $last.'metrics/precision(B)', $last.'metrics/recall(B)',
                    $last.'metrics/mAP50(B)', $last.'metrics/mAP50-95(B)')
                Write-Host ('Best mAP50-95: {0} (epoch {1})' -f $best.'metrics/mAP50-95(B)', $best.epoch)
            }
        } catch {
            Write-Host 'Results file is being updated; retrying...' -ForegroundColor Yellow
        }
    }

    if (-not $Once) {
        Write-Host 'Press Ctrl+C to stop watching. Training continues.' -ForegroundColor DarkGray
        Start-Sleep -Seconds $IntervalSeconds
    }
} while (-not $Once)
