$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$DataRaw = Join-Path $ProjectRoot "data\raw"
$DataNonSeq = Join-Path $ProjectRoot "data\non_sequencing"
$OutTsv = Join-Path $ProjectRoot "data\manifest\downloaded_files_verified.tsv"
$OutJson = Join-Path $ProjectRoot "data\manifest\download_manifest.json"

function Test-GzipMagic($path) {
    $fs = [System.IO.File]::OpenRead($path)
    try {
        $b1 = $fs.ReadByte(); $b2 = $fs.ReadByte()
        return ($b1 -eq 0x1F -and $b2 -eq 0x8B)
    } finally { $fs.Close() }
}

function Test-FileIntegrity($file) {
    $ext = $file.Extension.ToLower()
    if ($file.Length -le 0) { return "FAIL_EMPTY" }
    if ($ext -eq ".gz") {
        if (-not (Test-GzipMagic $file.FullName)) { return "FAIL_BAD_GZIP_HEADER" }
        return "OK_GZIP"
    }
    if ($ext -eq ".tar") {
        if ($file.Length -lt 1024) { return "FAIL_TINY_TAR" }
        return "OK_TAR"
    }
    if ($ext -eq ".xlsx") {
        $fs = [System.IO.File]::OpenRead($file.FullName)
        try {
            $b1 = $fs.ReadByte(); $b2 = $fs.ReadByte()
            if ($b1 -eq 0x50 -and $b2 -eq 0x4B) { return "OK_XLSX" } else { return "FAIL_BAD_ZIP" }
        } finally { $fs.Close() }
    }
    # Check it's not an HTML error page masquerading as CSV/TSV/TXT
    $head = Get-Content -LiteralPath $file.FullName -TotalCount 3 -ErrorAction SilentlyContinue
    $headStr = ($head -join " ")
    if ($headStr -match '<!DOCTYPE html|<html|404 Not Found|AccessDenied') {
        return "FAIL_HTML_ERROR"
    }
    return "OK_TEXT"
}

$records = @()
foreach ($scope in @(
    @{ Name="dataset_raw"; Path=$DataRaw },
    @{ Name="non_sequencing"; Path=$DataNonSeq }
)) {
    if (-not (Test-Path -LiteralPath $scope.Path)) { continue }
    $files = Get-ChildItem -LiteralPath $scope.Path -Recurse -File | Where-Object { $_.Extension -ne ".part" -and $_.Name -ne ".gitkeep" }
    foreach ($f in $files) {
        $rel = $f.FullName.Substring($ProjectRoot.Length + 1)
        $status = Test-FileIntegrity $f
        $sha = (Get-FileHash -LiteralPath $f.FullName -Algorithm SHA256).Hash.ToLower()
        $records += [PSCustomObject]@{
            scope          = $scope.Name
            relative_path  = $rel
            size_bytes     = $f.Length
            size_mb        = [math]::Round($f.Length / 1MB, 3)
            integrity      = $status
            sha256         = $sha
            last_write_utc = $f.LastWriteTimeUtc.ToString("yyyy-MM-ddTHH:mm:ssZ")
        }
    }
}

$records | Export-Csv -Path $OutTsv -Delimiter "`t" -NoTypeInformation -Encoding UTF8
$records | ConvertTo-Json -Depth 4 | Set-Content -Path $OutJson -Encoding UTF8

$totalMB = [math]::Round(($records | Measure-Object -Property size_bytes -Sum).Sum / 1MB, 2)
$bad = $records | Where-Object { $_.integrity -like "FAIL*" }
Write-Output "Verified $($records.Count) downloaded files (${totalMB} MB total). Failures: $($bad.Count)"
if ($bad.Count -gt 0) {
    $bad | Format-Table relative_path, size_mb, integrity -AutoSize
    exit 1
}
