# One-time scheduling handoff for the two already-running experiment workers.
$ErrorActionPreference = 'Stop'
$taskRoot = 'D:/mCloudDownload/experiments/20261110_sprint_robust_training/runs/lofo_v002'
$pending = @(
    @{ worker = 'even'; processId = 85268; completedFold = '00'; nextFold = '02' },
    @{ worker = 'odd'; processId = 78712; completedFold = '01'; nextFold = '03' }
)
$deadline = (Get-Date).AddMinutes(30)
while ($pending.Count -gt 0) {
    if ((Get-Date) -gt $deadline) { throw 'First-fold handoff timed out without altering pending processes.' }
    $remaining = @()
    foreach ($job in $pending) {
        $receiptPath = "$taskRoot/dense/folds/$($job.completedFold)/fit_result.json"
        if (-not (Test-Path -LiteralPath $receiptPath)) { $remaining += $job; continue }
        $receipt = Get-Content -LiteralPath $receiptPath -Raw | ConvertFrom-Json
        if ($receipt.epochs -ne 80) { throw 'Completed-fold receipt does not contain 80 epochs.' }
        $process = Get-CimInstance Win32_Process -Filter "ProcessId = $($job.processId)"
        if ($null -ne $process) {
            if ($process.CommandLine -notlike '*train_source_balanced.py*' -or $process.CommandLine -notlike '*lofo_v002*') {
                throw 'Refusing to stop a process whose experiment command does not match.'
            }
            Stop-Process -Id $job.processId
        }
        $nextEpochs = "$taskRoot/dense/folds/$($job.nextFold)/epochs.jsonl"
        $partialEpochs = if (Test-Path -LiteralPath $nextEpochs) { @(Get-Content -LiteralPath $nextEpochs).Count } else { 0 }
        @{
            timestamp = (Get-Date).ToString('o')
            process_id = $job.processId
            worker = $job.worker
            completed_dense_fold = $job.completedFold
            completed_fit_sha256 = (Get-FileHash -LiteralPath $receiptPath -Algorithm SHA256).Hash.ToLower()
            next_fold = $job.nextFold
            next_fold_completed_epochs = $partialEpochs
            reason = 'Complete first fold retained; remaining independent folds redistributed to at most eight single-thread workers.'
        } | ConvertTo-Json | Set-Content -LiteralPath "$taskRoot/workers/$($job.worker)/scheduling_stop.json" -Encoding UTF8
        Write-Output "Stopped $($job.worker) after completed dense fold $($job.completedFold); next-fold epochs=$partialEpochs"
    }
    $pending = $remaining
    if ($pending.Count -gt 0) { Start-Sleep -Seconds 1 }
}
