param([string]$Python = 'python', [string]$Runtime = '')
$ErrorActionPreference = 'Stop'
if (-not $Runtime) { $Runtime = Join-Path $PSScriptRoot 'outputs/demo-runtime' }
$Runtime = [IO.Path]::GetFullPath($Runtime)
if ($Runtime -match '[^\x00-\x7F]') { throw 'Pass an ASCII-only absolute path via -Runtime for ProPainter on Windows.' }
New-Item -ItemType Directory -Force $Runtime | Out-Null
$env:TMP = $Runtime
$env:TEMP = $Runtime
Push-Location $PSScriptRoot
try { & $Python -m app.ui.server --port 8765 } finally { Pop-Location }
exit $LASTEXITCODE
