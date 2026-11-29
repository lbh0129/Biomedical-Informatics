param(
  [ValidateSet('Check','EnvOnly','PublicTests','AllTests','PrepareData','FullReproduce')]
  [string]$Mode = 'Check',
  [string]$Python = '',
  [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_-]*$')]
  [string]$RunPrefix = ('course_repro_' + (Get-Date -Format 'yyyyMMdd_HHmmss'))
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot

if (-not $Python) {
  $venvDir = Join-Path $projectRoot '.venv-deep'
  $Python = Join-Path $venvDir 'Scripts\python.exe'
  if (-not (Test-Path -LiteralPath $Python)) {
    if ($Mode -eq 'Check') {
      Write-Output 'Environment .venv-deep not yet created. Run with -Mode EnvOnly or -Mode FullReproduce to auto-create and install pinned dependencies.'
      exit 0
    }
    & py -3.11 -m venv $venvDir
    if ($LASTEXITCODE -ne 0) { throw 'Failed to create Python 3.11 virtual environment (.venv-deep).' }
    & $Python -m pip install --only-binary=:all: -r (Join-Path $projectRoot 'requirements-deep-torch.txt')
    if ($LASTEXITCODE -ne 0) { throw 'Failed to install pinned CUDA PyTorch from requirements-deep-torch.txt.' }
    & $Python -m pip install --only-binary=:all: -r (Join-Path $projectRoot 'requirements-deep-lock.txt')
    if ($LASTEXITCODE -ne 0) { throw 'Failed to install pinned dependencies from requirements-deep-lock.txt.' }
  }
}
if (-not (Test-Path -LiteralPath $Python)) { throw "Python interpreter not found: $Python" }

$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = Join-Path $projectRoot 'src'
$env:PYTHONIOENCODING = 'utf-8'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'

function Ensure-PreparedData {
  $prepared = Join-Path $projectRoot 'data\processed\tcga_brca_v1'
  if (-not (Test-Path -LiteralPath (Join-Path $prepared 'prepared_checksums.json'))) {
    if (Test-Path -LiteralPath $prepared) { throw "Incomplete directory exists, refusing to overwrite: $prepared" }
    & $Python -m brca_fusion.download --annotations
    if ($LASTEXITCODE -ne 0) { throw 'Pinned TCGA-BRCA download failed.' }
    & $Python -m brca_fusion.data --output $prepared
    if ($LASTEXITCODE -ne 0) { throw '786-patient three-omics matching failed.' }
  }
}

switch ($Mode) {
  'Check' {
    $preparedReady = Test-Path -LiteralPath (Join-Path $projectRoot 'data\processed\tcga_brca_v1\prepared_checksums.json')
    & $Python -c "import json, pathlib; p=pathlib.Path('configs/course_refinement.json'); c=json.loads(p.read_text(encoding='utf-8')); print('Config verified:', c['primary_method'], 'Prepared data ready:', '$preparedReady')"
    if ($LASTEXITCODE -ne 0) { throw 'Preflight check failed.' }
  }
  'EnvOnly' {
    & $Python -c "import torch, sklearn, xgboost; print('Environment ready:', torch.__version__, 'CUDA available:', torch.cuda.is_available())"
    if ($LASTEXITCODE -ne 0) { throw 'Environment check failed.' }
  }
  'PublicTests' {
    $tmp = Join-Path ([IO.Path]::GetTempPath()) ('brca-course-pub-' + [guid]::NewGuid().ToString('N'))
    & $Python -m pytest tests --public-only -q --basetemp $tmp
    if ($LASTEXITCODE -ne 0) { throw 'Public CPU unit tests failed.' }
  }
  'AllTests' {
    $tmp = Join-Path ([IO.Path]::GetTempPath()) ('brca-course-gpu-' + [guid]::NewGuid().ToString('N'))
    & $Python -m pytest tests -q --basetemp $tmp
    if ($LASTEXITCODE -ne 0) { throw 'Unit/GPU tests failed.' }
  }
  'PrepareData' {
    Ensure-PreparedData
    Write-Output 'TCGA-BRCA patient-matched dataset verified and ready.'
  }
  'FullReproduce' {
    Ensure-PreparedData
    $gatedRel = 'results/deep_runs/' + $RunPrefix + '_gated'
    $gatedOut = Join-Path $projectRoot $gatedRel
    $refineOut = Join-Path $projectRoot ('results/deep_runs/' + $RunPrefix + '_refine')
    $runtimeCfg = Join-Path $projectRoot ('results/deep_runs/' + $RunPrefix + '_refinement_config.json')
    foreach ($p in @($gatedOut, $refineOut, $runtimeCfg)) {
      if (Test-Path -LiteralPath $p) { throw "Target path already exists, refusing to overwrite: $p" }
    }
    New-Item -ItemType Directory -Path (Split-Path -Parent $gatedOut) -Force | Out-Null

    & $Python -m brca_fusion_course.experiment --output $gatedOut --config (Join-Path $projectRoot 'configs\course_gated.json')
    if ($LASTEXITCODE -ne 0) { throw 'Stage 1 (7-method baseline & gated network) training failed.' }
    & $Python -m brca_fusion_course.report --run $gatedOut
    if ($LASTEXITCODE -ne 0) { throw 'Stage 1 checkpoint replay & report failed.' }
    & $Python -m brca_fusion_course.reference --run $gatedOut
    if ($LASTEXITCODE -ne 0) { throw 'Stage 1 baseline checkpoint manifest sealing failed.' }

    $cfgObj = Get-Content -LiteralPath (Join-Path $projectRoot 'configs\course_refinement.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    $cfgObj.baseline_run = $gatedRel
    ($cfgObj | ConvertTo-Json -Depth 10) | Set-Content -LiteralPath $runtimeCfg -Encoding UTF8

    & $Python -m brca_fusion_course.refinement --config $runtimeCfg --output $refineOut
    if ($LASTEXITCODE -ne 0) { throw 'Stage 2 (three-branch concatenation & modality dropout) training failed.' }
    & $Python -m brca_fusion_course.refinement_report --run $refineOut --output (Join-Path $refineOut 'report_release')
    if ($LASTEXITCODE -ne 0) { throw 'Stage 2 replay & release report failed.' }

    $tmp = Join-Path ([IO.Path]::GetTempPath()) ('brca-course-repro-test-' + [guid]::NewGuid().ToString('N'))
    & $Python -m pytest tests -q --basetemp $tmp
    if ($LASTEXITCODE -ne 0) { throw 'Post-reproduction test suite failed.' }
    Write-Output "Full reproduction completed and verified: $refineOut\report_release"
  }
}
