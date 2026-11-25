param([switch]$Phone, [switch]$UiOnly, [string]$PythonExe='')
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
if (-not $PythonExe) { $PythonExe = Join-Path $projectRoot '.venv/Scripts/python.exe' }
if (-not (Test-Path -LiteralPath $PythonExe)) { throw 'Python 3.11 proyek belum tersedia. Siapkan environment lokal terlebih dahulu.' }
if (-not $UiOnly -and -not (Test-Path -LiteralPath (Join-Path $projectRoot 'research/.local/models/active_full/bundle.joblib'))) { throw 'Ekspor model privat belum tersedia di research/.local/models/active_full/.' }
if ($Phone) {
    python (Join-Path $PSScriptRoot 'create_local_cert.py')
    if ($LASTEXITCODE -ne 0) { throw 'Pembuatan sertifikat belum berhasil. Jalankan create_local_cert.py dengan Python lokal yang memiliki cryptography.' }
    $arguments = @('-u', (Join-Path $PSScriptRoot 'server.py'), '--host', '0.0.0.0', '--port', '8443', '--http-port', '8765', '--cert', (Join-Path $PSScriptRoot '.local/cert.pem'), '--key', (Join-Path $PSScriptRoot '.local/key.pem'))
    if ($UiOnly) { $arguments += '--ui-only' }
    & $PythonExe @arguments
} else {
    $arguments = @('-u', (Join-Path $PSScriptRoot 'server.py'))
    if ($UiOnly) { $arguments += '--ui-only' }
    & $PythonExe @arguments
}
