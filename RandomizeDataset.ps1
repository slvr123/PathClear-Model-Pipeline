
# Randomize Dataset Files
$source = "C:\datasets\local\Espana-20261206T090753Z-1-001\Espana"
$output = "C:\datasets\local\Espana_Split"


# PATHCLEAR DATASET SPLITTER
# 60% Train / 30% Validation / 10% Test

$trainRatio = 0.60
$valRatio = 0.30
$testRatio = 0.10

# Validate paths
if (!(Test-Path $source)) {
    Write-Host "Source folder not found!" -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit
}

$sourceFull = (Resolve-Path $source).Path.TrimEnd('\')
$outputFull = [System.IO.Path]::GetFullPath($output).TrimEnd('\')

if ($sourceFull -eq $outputFull -or
    $sourceFull.StartsWith($outputFull + '\',
        [System.StringComparison]::OrdinalIgnoreCase)) {
    Write-Host "Unsafe output path. Check your folder paths." -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit
}

# Get source images
$files = @(Get-ChildItem $source -File |
    Where-Object { $_.Extension -match '\.(jpg|jpeg|png|bmp|webp)$' })

$total = $files.Count

if ($total -eq 0) {
    Write-Host "No images found!" -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit
}

# Remove previous output to prevent stale files
if (Test-Path $outputFull) {
    Remove-Item $outputFull -Recurse -Force
}

# Create fresh output folders
$trainFolder = Join-Path $outputFull "Train"
$valFolder = Join-Path $outputFull "Validation"
$testFolder = Join-Path $outputFull "Test"

New-Item -ItemType Directory -Force -Path $trainFolder, $valFolder, $testFolder | Out-Null

# Calculate SHA256 hashes to identify identical images
$hashedFiles = foreach ($file in $files) {
    $hash = (Get-FileHash $file.FullName -Algorithm SHA256).Hash

    [PSCustomObject]@{
        File = $file
        Hash = $hash
    }
}

# Group identical images together
$groups = @($hashedFiles | Group-Object Hash)

# Randomize the groups
$groups = @($groups | Sort-Object { Get-Random })

# Target image counts
$targets = @{
    Train = [math]::Round($total * $trainRatio)
    Validation = [math]::Round($total * $valRatio)
    Test = [math]::Round($total * $testRatio)
}

# Track assigned image counts
$counts = @{
    Train = 0
    Validation = 0
    Test = 0
}

$destinations = @{
    Train = $trainFolder
    Validation = $valFolder
    Test = $testFolder
}

# Assign each duplicate group to one split
foreach ($group in $groups) {

    $split = @("Train", "Validation", "Test") |
        Sort-Object { $counts[$_] / [math]::Max(1, $targets[$_]) } |
        Select-Object -First 1

    foreach ($item in $group.Group) {
        Copy-Item $item.File.FullName -Destination $destinations[$split]
        $counts[$split]++
    }
}

# Report results
Write-Host "`nDATASET SPLIT COMPLETE!" -ForegroundColor Green
Write-Host "Total original images: $total"
Write-Host "Unique image groups: $($groups.Count)"
Write-Host "Train: $($counts.Train)"
Write-Host "Validation: $($counts.Validation)"
Write-Host "Test: $($counts.Test)"

Read-Host "`nPress Enter to exit"
