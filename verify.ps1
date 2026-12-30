<#
.SYNOPSIS
Local deterministic verification runner for research projects.
Runs pytest, ruff lint, acronym/style checks, catalog-to-docs sync check,
scientific-prose-audit scanner, and astro-peer-reviewer deterministic audit
with zero agent token cost.
#>
param(
    [switch]$StrictAcronyms,
    [switch]$StrictSync,
    [switch]$PushGitHub
)

$ErrorActionPreference = "Continue"
$repoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Push-Location $repoRoot

$uvRun = if (Test-Path (Join-Path $repoRoot ".venv")) { @("uv", "run", "--no-sync") } else { @("uv", "run") }
function Invoke-UvRun([string[]]$CmdArgs) {
    $exe = $uvRun[0]
    $prefix = if ($uvRun.Count -gt 1) { $uvRun[1..($uvRun.Count - 1)] } else { @() }
    & $exe @prefix @CmdArgs
}

$failures = @()

Write-Host "`n=== 1/7: Unit & Regression Tests (pytest) ===" -ForegroundColor Cyan
Invoke-UvRun @("pytest", "-v")
if ($LASTEXITCODE -ne 0) { $failures += "pytest" }

Write-Host "`n=== 2/7: Ruff Static Lint ===" -ForegroundColor Cyan
$ruffCheck = Invoke-UvRun @("ruff", "check", "src", "scripts", "tests") 2>&1
if ($LASTEXITCODE -eq 0) {
    Write-Host "Ruff lint: OK"
} elseif ($ruffCheck -match "Failed to spawn|not found|No solution|403 Forbidden") {
    Write-Host "Skipped: ruff not installed in environment." -ForegroundColor Yellow
} else {
    $ruffCheck | Write-Host
    $failures += "ruff"
}

Write-Host "`n=== 3/7: Acronym Coverage & Style Guardrails ===" -ForegroundColor Cyan
$acronymScript = Join-Path $repoRoot "scripts\check_acronyms.py"
if (Test-Path $acronymScript) {
    if ($StrictAcronyms) {
        Invoke-UvRun @("python", $acronymScript, "--repo", $repoRoot, "--strict")
    } else {
        Invoke-UvRun @("python", $acronymScript, "--repo", $repoRoot)
    }
    if ($LASTEXITCODE -ne 0) { $failures += "check_acronyms" }
} else {
    Write-Host "Skipped: scripts\check_acronyms.py not found." -ForegroundColor Yellow
}

Write-Host "`n=== 4/7: Catalog-to-Docs Sync Check ===" -ForegroundColor Cyan
$syncScript = Join-Path $repoRoot "scripts\check_results_sync.py"
if (Test-Path $syncScript) {
    if ($StrictSync) {
        Invoke-UvRun @("python", $syncScript, "--repo", $repoRoot, "--strict")
    } else {
        Invoke-UvRun @("python", $syncScript, "--repo", $repoRoot)
    }
    if ($LASTEXITCODE -ne 0) { $failures += "check_results_sync" }
} else {
    Write-Host "Skipped: scripts\check_results_sync.py not found." -ForegroundColor Yellow
}

Write-Host "`n=== 5/7: Skydex Drafts Check (short_description <= 120 chars) ===" -ForegroundColor Cyan
$skydexScript = Join-Path $repoRoot "scripts\check_skydex_drafts.py"
if (Test-Path $skydexScript) {
    Invoke-UvRun @("python", $skydexScript, "--repo", $repoRoot)
    if ($LASTEXITCODE -ne 0) { $failures += "check_skydex_drafts" }
} else {
    Write-Host "Skipped: scripts\check_skydex_drafts.py not found." -ForegroundColor Yellow
}

Write-Host "`n=== 6/7: Scientific Prose Scanner ===" -ForegroundColor Cyan
$localProseScanner = Join-Path $repoRoot "scripts\scan_prose.py"
$globalProseScanner = Join-Path $HOME ".gemini\config\skills\scientific-prose-audit\scripts\scan_prose.py"
$proseScanner = if (Test-Path $localProseScanner) { $localProseScanner } else { $globalProseScanner }
if (Test-Path $proseScanner) {
    $docTargets = @()
    if (Test-Path (Join-Path $repoRoot "README.md")) {
        $docTargets += (Get-Item (Join-Path $repoRoot "README.md"))
    }
    foreach ($dir in @("docs", "paper")) {
        $fullDir = Join-Path $repoRoot $dir
        if (Test-Path $fullDir) {
            $docTargets += Get-ChildItem -Path $fullDir -Include *.md, *.tex -File
        }
    }
    foreach ($doc in $docTargets) {
        Write-Host "--- $($doc.Name) ---" -ForegroundColor DarkGray
        Invoke-UvRun @("python", $proseScanner, $doc.FullName)
        if ($LASTEXITCODE -ne 0) { $failures += "scan_prose:$($doc.Name)" }
    }
} else {
    Write-Host "Skipped: scan_prose.py not found." -ForegroundColor Yellow
}

Write-Host "`n=== 7/7: Astro Peer-Reviewer Deterministic Audit ===" -ForegroundColor Cyan
$peerReviewer = Join-Path $HOME ".gemini\antigravity\scratch\astro-peer-reviewer\scripts\run_peer_review.py"
if (Test-Path $peerReviewer) {
    New-Item -ItemType Directory -Force -Path (Join-Path $repoRoot "reports") | Out-Null
    $outJson = Join-Path $repoRoot "reports\peer_review_audit.json"
    Invoke-UvRun @("python", $peerReviewer, "--repo", $repoRoot, "--out-json", $outJson)
    if ($LASTEXITCODE -ne 0) { $failures += "astro-peer-reviewer" }
} else {
    Write-Host "Skipped: astro-peer-reviewer not found at $peerReviewer" -ForegroundColor Yellow
}

Pop-Location

Write-Host "`n=== Verification Summary ===" -ForegroundColor Cyan
if ($failures.Count -eq 0) {
    Write-Host "ALL CHECKS PASSED." -ForegroundColor Green
    if ($PushGitHub) {
        $autoPush = Join-Path $repoRoot "scripts\auto_publish_github.py"
        if (Test-Path $autoPush) {
            Write-Host "`n=== Auto-Publishing Verified Results to GitHub ===" -ForegroundColor Cyan
            Invoke-UvRun @("python", $autoPush, "--repo", $repoRoot, "--skip-checks")
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        }
    }
    exit 0
} else {
    Write-Host ("FAILED CHECKS: " + ($failures -join ", ")) -ForegroundColor Red
    exit 1
}
