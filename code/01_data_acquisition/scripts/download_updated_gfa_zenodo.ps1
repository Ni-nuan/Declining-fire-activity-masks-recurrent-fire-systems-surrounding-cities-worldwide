param(
    [string]$Root = ".",
    [string]$RecordId = "11400062",
    [string]$ZenodoIp = "",
    [string[]]$IncludeFiles = @(),
    [int]$MaxAttempts = 12,
    [switch]$UseDirectLinks,
    [switch]$SkipDownload
)

$ErrorActionPreference = "Stop"

function New-Dir($Path) {
    if (-not (Test-Path -LiteralPath $Path)) {
        New-Item -ItemType Directory -Force -Path $Path | Out-Null
    }
}

function Format-Bytes([double]$Bytes) {
    if ($Bytes -ge 1GB) { return "{0:N2} GiB" -f ($Bytes / 1GB) }
    if ($Bytes -ge 1MB) { return "{0:N2} MiB" -f ($Bytes / 1MB) }
    if ($Bytes -ge 1KB) { return "{0:N2} KiB" -f ($Bytes / 1KB) }
    return "{0:N0} B" -f $Bytes
}

function Save-Url($Url, $OutFile, [int64]$ExpectedBytes, [string]$ZenodoIp = "", [int]$MaxAttempts = 12) {
    for ($attempt = 1; $attempt -le $MaxAttempts; $attempt++) {
        $before = 0
        if (Test-Path -LiteralPath $OutFile) {
            $before = (Get-Item -LiteralPath $OutFile).Length
            if ($before -eq $ExpectedBytes) {
                Write-Host "OK existing: $OutFile ($(Format-Bytes $before))"
                return
            }
            if ($before -gt $ExpectedBytes) {
                throw "Existing file is larger than expected: $OutFile ($(Format-Bytes $before) / $(Format-Bytes $ExpectedBytes))."
            }
            Write-Host "Resuming partial file: $OutFile ($(Format-Bytes $before) / $(Format-Bytes $ExpectedBytes)); attempt $attempt of $MaxAttempts"
        }
        else {
            Write-Host "Downloading: $OutFile; attempt $attempt of $MaxAttempts"
        }

        $args = @(
            "-L",
            "--fail",
            "--show-error",
            "--no-progress-meter",
            "--retry", "8",
            "--retry-delay", "10",
            "--retry-all-errors",
            "--retry-connrefused",
            "-C", "-",
            "-o", $OutFile
        )
        if ($ZenodoIp) {
            $args += @("--resolve", "zenodo.org:443:$ZenodoIp")
        }
        $args += $Url
        & curl.exe @args
        $exitCode = $LASTEXITCODE

        $after = 0
        if (Test-Path -LiteralPath $OutFile) {
            $after = (Get-Item -LiteralPath $OutFile).Length
        }
        if ($after -eq $ExpectedBytes) {
            return
        }
        if ($attempt -eq $MaxAttempts) {
            throw "Download incomplete after $MaxAttempts attempts for $Url. Current size: $(Format-Bytes $after) / $(Format-Bytes $ExpectedBytes). Last curl exit code: $exitCode."
        }

        Write-Host "Download interrupted. Current size: $(Format-Bytes $after) / $(Format-Bytes $ExpectedBytes). Retrying in 10 seconds..."
        Start-Sleep -Seconds 10
    }
}

function Test-Md5($FilePath, $ExpectedChecksum) {
    if (-not $ExpectedChecksum -or $ExpectedChecksum -notmatch "^md5:") { return $true }
    $expected = $ExpectedChecksum.Substring(4).ToLowerInvariant()
    $actual = (Get-FileHash -LiteralPath $FilePath -Algorithm MD5).Hash.ToLowerInvariant()
    if ($actual -ne $expected) {
        throw "MD5 mismatch for $FilePath. Expected $expected, got $actual."
    }
    return $true
}

$rootPath = Resolve-Path -LiteralPath $Root
$rawDir = Join-Path $rootPath "data\raw\updated_gfa"
$metadataDir = Join-Path $rootPath "data\raw\metadata"
New-Dir $rawDir
New-Dir $metadataDir

$recordJson = Join-Path $metadataDir "zenodo_updated_gfa_$RecordId.json"
$manifestCsv = Join-Path $metadataDir "updated_gfa_zenodo_manifest.csv"
$apiUrl = "https://zenodo.org/api/records/$RecordId"

Write-Host "Fetching Zenodo record metadata: $apiUrl"
if ($ZenodoIp) {
    & curl.exe -L --fail --resolve "zenodo.org:443:$ZenodoIp" -o $recordJson $apiUrl
    if ($LASTEXITCODE -ne 0) {
        throw "curl failed with exit code $LASTEXITCODE for $apiUrl"
    }
}
else {
    Invoke-WebRequest -Uri $apiUrl -OutFile $recordJson -UseBasicParsing
}

$record = Get-Content -LiteralPath $recordJson -Raw | ConvertFrom-Json
$allFiles = $record.files | ForEach-Object {
    $downloadUrl = $_.links.self
    if ($UseDirectLinks) {
        $downloadUrl = "https://zenodo.org/records/$RecordId/files/$([uri]::EscapeDataString($_.key))?download=1"
    }
    [pscustomobject]@{
        dataset = "Updated_Global_Fire_Atlas"
        record_id = $RecordId
        file_name = $_.key
        expected_bytes = [int64]$_.size
        expected_size = Format-Bytes ([double]$_.size)
        checksum = $_.checksum
        url = $downloadUrl
    }
} | Sort-Object file_name

$allFiles | Export-Csv -NoTypeInformation -Encoding UTF8 -Path $manifestCsv
$files = $allFiles
if ($IncludeFiles.Count -gt 0) {
    $includeSet = @{}
    foreach ($item in $IncludeFiles) {
        foreach ($name in ($item -split ",")) {
            $trimmed = $name.Trim()
            if ($trimmed) {
                $includeSet[$trimmed] = $true
            }
        }
    }
    $files = @($files | Where-Object { $includeSet.ContainsKey($_.file_name) })
}

$total = ($files | Measure-Object -Property expected_bytes -Sum).Sum
Write-Host "Files listed: $($files.Count); expected total: $(Format-Bytes $total)"
Write-Host "Manifest: $manifestCsv"

if ($SkipDownload) {
    return
}

foreach ($file in $files) {
    $outFile = Join-Path $rawDir $file.file_name
    Save-Url -Url $file.url -OutFile $outFile -ExpectedBytes ([int64]$file.expected_bytes) -ZenodoIp $ZenodoIp -MaxAttempts $MaxAttempts
    Test-Md5 -FilePath $outFile -ExpectedChecksum $file.checksum | Out-Null
    Write-Host "Verified MD5: $($file.file_name)"
}

Write-Host ""
Write-Host "Updated GFA raw data size:"
Get-ChildItem -LiteralPath $rawDir -File |
    Measure-Object -Property Length -Sum |
    ForEach-Object { Write-Host "  $(Format-Bytes $_.Sum) in $rawDir" }
