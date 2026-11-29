param(
 [ValidateSet('Train','Report','Check')][string]$Mode='Train',
 [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_-]*$')][string]$RunName=('course_refine_'+(Get-Date -Format 'yyyyMMdd_HHmmss'))
)
$ErrorActionPreference='Stop'
$taskRoot=Split-Path -Parent $PSScriptRoot
$taskPython=Join-Path $taskRoot '.venv-deep/Scripts/python.exe'
$env:PYTHONPATH=Join-Path $taskRoot 'src'
$taskOutput=Join-Path $taskRoot ('results/deep_runs/'+$RunName)
$taskConfig=Join-Path $taskRoot 'configs/course_refinement.json'
if (-not (Test-Path -LiteralPath $taskPython)) { throw 'Missing .venv-deep Python. Follow the project GPU environment instructions.' }
if (-not (Test-Path -LiteralPath (Join-Path $taskRoot 'data/processed/tcga_brca_v1/prepared_checksums.json'))) { throw 'Prepared TCGA data are required. Follow the original project README data preparation before this experiment.' }
if ($Mode -eq 'Check') {
 Write-Output 'Python and prepared-data manifest found. No training or replay executed by this preflight.'
 Write-Output "Configuration: $taskConfig"
 Write-Output "Requested output: $taskOutput"
 exit 0
}
if ($Mode -eq 'Report') {
 $taskReport=Join-Path $taskOutput ('report_replay_'+(Get-Date -Format 'yyyyMMdd_HHmmss'))
 & $taskPython -m brca_fusion_course.refinement_report --run $taskOutput --output $taskReport
 if ($LASTEXITCODE -ne 0) { throw 'Checkpoint replay/report failed.' }
 exit 0
}
if (Test-Path -LiteralPath $taskOutput) { throw 'Existing result preserved; use a new RunName.' }
$taskCfg=Get-Content -LiteralPath $taskConfig -Raw | ConvertFrom-Json
$taskBaseline=Join-Path $taskRoot $taskCfg.baseline_run
if (-not (Test-Path -LiteralPath $taskBaseline)) {
 & $taskPython -m brca_fusion_course.experiment --output $taskBaseline --config (Join-Path $taskRoot 'configs/course_gated.json')
 if ($LASTEXITCODE -ne 0) { throw 'Required course baseline training failed.' }
}
if (-not (Test-Path -LiteralPath (Join-Path $taskBaseline 'training_complete.json'))) { throw 'Existing baseline is incomplete. Inspect it; no files will be replaced.' }
if (-not (Test-Path -LiteralPath (Join-Path $taskBaseline 'report'))) {
 & $taskPython -m brca_fusion_course.report --run $taskBaseline
 if ($LASTEXITCODE -ne 0) { throw 'Required baseline replay failed.' }
}
& $taskPython -m brca_fusion_course.reference --run $taskBaseline
if ($LASTEXITCODE -ne 0) { throw 'Required baseline fingerprint validation failed.' }
& $taskPython -m brca_fusion_course.refinement --config $taskConfig --output $taskOutput
if ($LASTEXITCODE -ne 0) { throw 'Refinement training failed; inspect the saved state before retrying.' }
& $taskPython -m brca_fusion_course.refinement_report --run $taskOutput --output (Join-Path $taskOutput 'report_release')
if ($LASTEXITCODE -ne 0) { throw 'Refinement replay/report failed.' }
