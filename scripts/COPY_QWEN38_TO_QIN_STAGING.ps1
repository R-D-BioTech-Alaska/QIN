# Copy the exact installed Qwen3.8 abliterated model blobs into QIN's
# approved BRAIN_DATA root without changing the original Ollama model.
# Run locally: powershell -NoProfile -ExecutionPolicy Bypass -File N:\QIN\scripts\COPY_QWEN38_TO_QIN_STAGING.ps1
# Only B:\QELM-Training\Brain\QIN_MODEL_STAGING is written.
$ErrorActionPreference = 'Stop'
$sourceRoot = 'I:\AI\Q3_K-GGUF\blobs'
$destinationRoot = 'B:\QELM-Training\Brain\QIN_MODEL_STAGING\Qwen38Abliterated'
$receiptFile = 'N:\QIN\benchmarks\results\qwen38_transfer_receipt.json'
$hashes = @(
  '6c2c13cef89238c3604d756b07b3ef5fafebbd61095feb8553ff449c95e4c1c6',
  'c9a09064683620bea3d3bfed5d4462e1a97a7d2fff7e5045d6862a0a85eeb5b5'
)
if (-not (Test-Path -LiteralPath $sourceRoot -PathType Container)) {
  throw "The original Ollama model source was not found at $sourceRoot"
}
$files = @()
$required = [int64]0
foreach ($digest in $hashes) {
  $filename = "sha256-$digest"
  $sourceFile = Join-Path $sourceRoot $filename
  if (-not (Test-Path -LiteralPath $sourceFile -PathType Leaf)) {
    throw "Required Ollama model blob missing: $sourceFile"
  }
  $source = Get-Item -LiteralPath $sourceFile
  $target = Join-Path $destinationRoot $filename
  $needCopy = $true
  if (Test-Path -LiteralPath $target -PathType Leaf) {
    $have = Get-Item -LiteralPath $target
    if ($have.Length -eq $source.Length) {
      $existingHash = (Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash.ToLowerInvariant()
      if ($existingHash -eq $digest) { $needCopy = $false }
    }
  }
  if ($needCopy) { $required += $source.Length }
  $files += [pscustomobject]@{
    digest = $digest
    filename = $filename
    source = $sourceFile
    target = $target
    bytes = $source.Length
    needs_copy = $needCopy
  }
}
$disk = Get-PSDrive -Name B
$minimumHeadroom = [int64](8GB)
if ([int64]$disk.Free -lt ($required + $minimumHeadroom)) {
  throw ("Insufficient B: space. Need {0} GB plus 8 GB headroom; free {1} GB" -f
    ([math]::Round($required / 1GB, 2)),([math]::Round($disk.Free / 1GB, 2)))
}
New-Item -ItemType Directory -Path $destinationRoot -Force | Out-Null
Write-Host "QIN staging: $destinationRoot"
Write-Host ("Total input blobs: {0} GB; bytes to copy: {1} GB" -f
  ([math]::Round((($files | Measure-Object -Property bytes -Sum).Sum) / 1GB, 2)),
  ([math]::Round($required / 1GB, 2)))
foreach ($item in $files) {
  # The source file is never moved, deleted, renamed, or modified.
  $expected = $item.digest
  $srcHash = (Get-FileHash -LiteralPath $item.source -Algorithm SHA256).Hash.ToLowerInvariant()
  if ($srcHash -ne $expected) {
    throw "Original model digest mismatch for $($item.filename); refusing transfer."
  }
  if ($item.needs_copy) {
    $tmp = $item.target + '.qin-partial'
    if (Test-Path -LiteralPath $tmp) {
      throw "Existing partial file requires inspection: $tmp"
    }
    Write-Host "Copying $($item.filename) ... "
    Copy-Item -LiteralPath $item.source -Destination $tmp -ErrorAction Stop
    $tmpHash = (Get-FileHash -LiteralPath $tmp -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($tmpHash -ne $expected) {
      throw "Destination digest mismatch; original preserved. Partial remains at $tmp"
    }
    if (Test-Path -LiteralPath $item.target) {
      throw "Destination exists; refusing to overwrite without inspection: $($item.target)"
    }
    Move-Item -LiteralPath $tmp -Destination $item.target -ErrorAction Stop
  }
  $finalHash = (Get-FileHash -LiteralPath $item.target -Algorithm SHA256).Hash.ToLowerInvariant()
  if ($finalHash -ne $expected) {
    throw "Staged digest invalid: $($item.target)"
  }
  Write-Host ("VERIFIED {0}: {1} bytes SHA256 {2}" -f $item.filename,$item.bytes,$finalHash)
}
$receipt = [ordered]@{
  schema = 'qin.qwen38_staging_receipt.v1'
  status = 'complete'
  utc = [DateTime]::UtcNow.ToString('o')
  target_model = 'huihui_ai/Qwen3.8-abliterated:27b'
  destination = $destinationRoot
  files = @($files | ForEach-Object { [ordered]@{ file=$_.filename; bytes=$_.bytes; sha256=$_.digest } })
  original_model_preserved = $true
  changed_other_repositories = $false
}
$receipt | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $receiptFile -Encoding UTF8
Write-Host "QIN_MODEL_STAGING_READY: $receiptFile"
Write-Host 'Running the QIN-native GGUF checkpoint and weight-slice test ...'
$python = 'C:\Users\inser\AppData\Local\Programs\Python\Python311\python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
  throw "The validated QIN Python environment is missing: $python"
}
Push-Location 'N:\QIN'
try {
  & $python -m qin qwen38-checkpoint --verify-sha256 --probe-row
  if ($LASTEXITCODE -ne 0) {
    throw "QIN native staged-weight probe failed with exit code $LASTEXITCODE"
  }
} finally {
  Pop-Location
}
Write-Host 'QIN STAGING + NATIVE WEIGHT SLICE: PASSED'
