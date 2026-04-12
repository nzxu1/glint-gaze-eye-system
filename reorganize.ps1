# reorganize.ps1 — Run from your repo root in PowerShell
# Usage: .\reorganize.ps1

Write-Host "Creating directory layout..."
New-Item -ItemType Directory -Force -Path "src\glint_gaze" | Out-Null
New-Item -ItemType Directory -Force -Path "scripts"         | Out-Null

Write-Host "Moving core source modules..."
$coreFiles = "config.py", "fusion.py", "gaze_branch.py", "glint_branch.py", "report.py", "scan.py"
foreach ($file in $coreFiles) {
    if (Test-Path $file) {
        git mv $file "src/glint_gaze/$file"
        Write-Host "  moved $file -> src/glint_gaze/$file"
    }
}

Write-Host "Moving training / data-prep scripts..."
$scriptFiles = "train.py", "prepare_data.py"
foreach ($file in $scriptFiles) {
    if (Test-Path $file) {
        git mv $file "scripts/$file"
        Write-Host "  moved $file -> scripts/$file"
    }
}

Write-Host ""
Write-Host "Done! Now:"
Write-Host "  1. Copy in the new main.py, src\glint_gaze\__init__.py, and pyproject.toml"
Write-Host "  2. Fix cross-imports (see RESTRUCTURE.md)"
Write-Host "  3. git add . && git commit -m 'refactor: move source into src/glint_gaze'"
Write-Host "  4. git push"