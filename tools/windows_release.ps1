# Запускать в чистой одноразовой Windows VM. Входные фотографии только читаются.
[CmdletBinding()]
param(
    [string]$Previous,
    [Parameter(Mandatory)][string]$Candidate,
    [Parameter(Mandatory)][string]$Jpeg,
    [Parameter(Mandatory)][string]$Raw,
    [switch]$InternalUnsigned
)
$ErrorActionPreference = 'Stop'
$candidateFile = Get-Item -LiteralPath $Candidate
if (-not $InternalUnsigned -and (Get-AuthenticodeSignature -LiteralPath $candidateFile.FullName).Status -ne 'Valid') {
    throw 'Candidate Authenticode signature is not valid.'
}
$uninstallKey = 'Software\Microsoft\Windows\CurrentVersion\Uninstall\PhotoRanker'
if ((Test-Path -LiteralPath "HKCU:\$uninstallKey") -or (Test-Path -LiteralPath "HKLM:\$uninstallKey")) {
    throw 'Use a fresh disposable Windows VM.'
}
$work = New-Item -ItemType Directory -Path (Join-Path $env:TEMP ("PhotoRanker-QA-" + [guid]::NewGuid()))
$install = Join-Path $work.FullName 'app'
$python = Join-Path $install 'runtime\python\python.exe'
$probe = Join-Path $PSScriptRoot 'windows_release_smoke.py'
$source = New-Item -ItemType Directory -Path (Join-Path $work.FullName 'source')
Copy-Item -LiteralPath $Jpeg -Destination (Join-Path $source.FullName 'frame.jpg')
Copy-Item -LiteralPath $Raw -Destination (Join-Path $source.FullName ('frame' + [IO.Path]::GetExtension($Raw)))
function Install-PackageFile($file, $options) {
    $result = Start-Process -FilePath $file.FullName -ArgumentList "$options /D=$install" -WindowStyle Hidden -Wait -PassThru
    if ($result.ExitCode -ne 0) { throw "Installer exit code $($result.ExitCode)" }
}
function Get-RuntimeVersion {
    $version = & $python -c 'import photoranker; print(photoranker.__version__)'
    if ($LASTEXITCODE) { throw 'Cannot start installed Python.' }
    return [version]$version
}
if ($Previous) {
    Install-PackageFile (Get-Item -LiteralPath $Previous) '/S'
    $oldVersion = Get-RuntimeVersion
} else {
    Install-PackageFile $candidateFile '/S'
}
& $python $probe seed $work.FullName
if ($LASTEXITCODE) { throw "Clean install failed. Logs in $work" }
if ($Previous) {
    Install-PackageFile $candidateFile '/S /UPDATE'
    $newVersion = Get-RuntimeVersion
    if ($newVersion -le $oldVersion) { throw "Version did not increase: $oldVersion to $newVersion" }
}
& $python $probe verify $work.FullName
if ($LASTEXITCODE) { throw "Upgrade failed. Logs in $work" }
Write-Output "PhotoRanker $(Get-RuntimeVersion) passed. Logs in $work"
