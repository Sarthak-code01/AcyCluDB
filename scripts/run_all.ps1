<#
.SYNOPSIS
    AcyCluDB SIGMOD 2027 One-Command Windows PowerShell Runner.
#>
[CmdletBinding()]
param(
    [ValidateSet("demo", "confirm", "reproduce", "eval-full", "figures")]
    [string]$Task = "demo",

    [ValidateSet("fast", "full")]
    [string]$Scale = "fast",

    [int]$Seeds = 5,
    [int]$Port = 8080
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot

try {
    if (-not $env:STREAM_DSN) {
        $env:STREAM_DSN = "host=127.0.0.1 port=55439 dbname=streamdb user=stream password=local_demo_only"
    }

    $PythonExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
    if (-not (Test-Path $PythonExe)) {
        $PythonExe = "python"
    }

    Write-Host "[AcyCluDB] Task=$Task | Python=$PythonExe | DSN=$env:STREAM_DSN" -ForegroundColor Cyan

    function Start-PostgresAndMigrate {
        Write-Host "[AcyCluDB] Starting PostgreSQL 17 container (if Docker is running)..." -ForegroundColor Yellow
        try {
            docker compose up -d | Out-Null
            Start-Sleep -Seconds 2
        }
        catch {
            Write-Host "  ! Docker compose skipped (continuing with local WAL mirror fallback)" -ForegroundColor DarkYellow
        }

        $pyCheck = @"
import os, sys
if r"$RepoRoot" not in sys.path:
    sys.path.insert(0, r"$RepoRoot")
try:
    import psycopg
    from streamlab.mvcc_compactor import MVCCCompactor
    c = psycopg.connect(os.environ["STREAM_DSN"], connect_timeout=3)
    MVCCCompactor.apply_migration(c)
    c.close()
    print("  PostgreSQL 17 MVCC migration verified")
except Exception as e:
    print("  PostgreSQL migration skipped:", e)
"@

        $tmpPy = Join-Path $env:TEMP "acycludb_pg_migrate.py"
        Set-Content -Path $tmpPy -Value $pyCheck -Encoding UTF8
        try {
            & $PythonExe $tmpPy
        }
        finally {
            Remove-Item -Path $tmpPy -ErrorAction SilentlyContinue
        }
    }

    switch ($Task) {
        "demo" {
            Start-PostgresAndMigrate
            Write-Host "[AcyCluDB] Launching Mission-Control Cockpit at http://localhost:$Port" -ForegroundColor Green
            & $PythonExe -m uvicorn ui.app:app --host 0.0.0.0 --port $Port
        }

        "confirm" {
            $PreviousPreference = $ErrorActionPreference
            $ErrorActionPreference = "Continue"
            try {
                if (Test-Path "scripts\confirm.py") {
                    Write-Host "[AcyCluDB] Running scripts/confirm.py..." -ForegroundColor Yellow
                    & $PythonExe scripts\confirm.py
                    if ($LASTEXITCODE -ne 0) {
                        throw "confirm.py failed with exit code $LASTEXITCODE"
                    }
                }

                Write-Host "[AcyCluDB] Running full unittest discovery..." -ForegroundColor Yellow
                & $PythonExe -m unittest discover -s tests -v
                if ($LASTEXITCODE -ne 0) {
                    throw "Unittest discovery failed with exit code $LASTEXITCODE"
                }
            }
            finally {
                $ErrorActionPreference = $PreviousPreference
            }
        }

        "reproduce" {
            Write-Host "[AcyCluDB] Running sigmod_eval.py (--scale $Scale --seeds $Seeds)..." -ForegroundColor Yellow
            & $PythonExe scripts\sigmod_eval.py --scale $Scale --seeds $Seeds

            Write-Host "[AcyCluDB] Generating publication vector-PDF figures..." -ForegroundColor Yellow
            & $PythonExe scripts\make_figures.py

            Write-Host "[AcyCluDB] Reproduction complete! See results\sigmod_eval\summary.json and paper\figures\*.pdf" -ForegroundColor Green
        }

        "eval-full" {
            & $PythonExe scripts\sigmod_eval.py --scale full --seeds 5
            & $PythonExe scripts\make_figures.py
            Write-Host "[AcyCluDB] Full 5-seed SIGMOD reproduction complete!" -ForegroundColor Green
        }

        "figures" {
            & $PythonExe scripts\make_figures.py
        }
    }
}
finally {
    Pop-Location
}