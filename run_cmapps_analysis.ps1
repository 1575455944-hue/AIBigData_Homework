$ErrorActionPreference = "Stop"

$root = "C:\Users\116116\Desktop\codex_data"
$python = Join-Path $root ".venv\Scripts\python.exe"
$script = Join-Path $root "cmapps_rul_analysis.py"
$dataDir = Join-Path $root "CMAPSSData"
$outputDir = Join-Path $root "analysis_outputs"

& $python $script `
  --data-dir $dataDir `
  --subset FD001 `
  --output-dir $outputDir `
  --lstm-epochs 12

