param([ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_-]*$')][string]$RunName = ('course_gated_' + (Get-Date -Format 'yyyyMMdd_HHmmss')))
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$env:PYTHONPATH = Join-Path $projectRoot 'src'
$taskPython = Join-Path $projectRoot '.venv-deep/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $taskPython)) { throw 'Prepare the GPU environment using requirements-deep-torch.txt and requirements-deep-lock.txt first.' }
$runOutput = Join-Path $projectRoot ('results/deep_runs/' + $RunName)
if (Test-Path -LiteralPath $runOutput) { throw 'Existing output preserved. Choose a new run name.' }
& $taskPython -m brca_fusion_course.experiment --output $runOutput --config (Join-Path $projectRoot 'configs/course_gated.json')
if ($LASTEXITCODE -ne 0) { throw 'Training failed; inspect logs before retrying.' }
& $taskPython -m brca_fusion_course.report --run $runOutput
if ($LASTEXITCODE -ne 0) { throw 'Reporting or replay failed.' }
