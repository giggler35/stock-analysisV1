# =============================================================================
# push_to_github.ps1
# Run this ONCE from inside the Stock_Analysis folder in PowerShell:
#
#   cd "C:\Users\sachi\Stock_Analysis"
#   .\push_to_github.ps1
#
# Requirements: GitHub CLI  →  winget install GitHub.cli
# =============================================================================

$REPO   = "stock-analysisV1"
$OWNER  = "giggler35"
$REMOTE = "https://github.com/$OWNER/$REPO.git"

Write-Host ""
Write-Host "=============================================" -ForegroundColor Cyan
Write-Host "  Stock Analysis Tool — GitHub Push Script" -ForegroundColor Cyan
Write-Host "=============================================" -ForegroundColor Cyan
Write-Host ""

# ── 1. Check gh CLI is installed ─────────────────────────────────────────────
if (-not (Get-Command gh -ErrorAction SilentlyContinue)) {
    Write-Host "ERROR: GitHub CLI (gh) is not installed." -ForegroundColor Red
    Write-Host ""
    Write-Host "Install it with:" -ForegroundColor Yellow
    Write-Host "   winget install GitHub.cli" -ForegroundColor White
    Write-Host ""
    Write-Host "Then re-run this script." -ForegroundColor Yellow
    exit 1
}

# ── 2. Log in if needed ───────────────────────────────────────────────────────
$authStatus = gh auth status 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "Logging in to GitHub (browser will open)..." -ForegroundColor Yellow
    gh auth login --web --git-protocol https
}

# ── 3. Create the repo on GitHub ─────────────────────────────────────────────
Write-Host "Creating GitHub repo: $OWNER/$REPO ..." -ForegroundColor Yellow
gh repo create $REPO `
    --public `
    --description "AI-powered stock analysis: 43 indicators, ML price prediction, sentiment engine, DCF, portfolio risk, backtesting & screener" `
    --homepage "https://$OWNER.github.io/$REPO/"

if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "Repo may already exist — continuing to push..." -ForegroundColor Yellow
}

# ── 4. Add remote & push ──────────────────────────────────────────────────────
Write-Host ""
Write-Host "Setting remote origin to: $REMOTE" -ForegroundColor Yellow
git remote remove origin 2>$null
git remote add origin $REMOTE

Write-Host "Pushing to GitHub..." -ForegroundColor Yellow
git push -u origin main

if ($LASTEXITCODE -eq 0) {
    Write-Host ""
    Write-Host "=============================================" -ForegroundColor Green
    Write-Host "  SUCCESS!" -ForegroundColor Green
    Write-Host "=============================================" -ForegroundColor Green
    Write-Host ""
    Write-Host "  Repo   : https://github.com/$OWNER/$REPO" -ForegroundColor White
    Write-Host "  Pages  : Settings > Pages > Branch: main / Folder: /docs" -ForegroundColor White
    Write-Host "  App    : https://share.streamlit.io  (select app.py)" -ForegroundColor White
    Write-Host ""
} else {
    Write-Host ""
    Write-Host "Push failed. Check your credentials and try again." -ForegroundColor Red
    exit 1
}
