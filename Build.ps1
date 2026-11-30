[CmdletBinding()]
param([string]$Ptxas, [switch]$DeltaNvfp4Prefill, [switch]$DeltaTensorDecode)
$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    $cargoBin = Join-Path $env:USERPROFILE '.cargo\bin'
    $env:Path = "$cargoBin;$env:Path"
    if ($Ptxas) { $env:PTXAS = (Resolve-Path -LiteralPath $Ptxas).Path }
    $featureArgs = @()
    $executable = 'rust-ninfer.exe'
    if ($DeltaTensorDecode) {
        $featureArgs = @('--features', 'delta-tensor-decode')
        $executable = 'rust-ninfer-tensor-decode.exe'
    } elseif ($DeltaNvfp4Prefill) {
        $featureArgs = @('--features', 'delta-nvfp4-prefill')
        $executable = 'rust-ninfer-prefill.exe'
    }
    & cargo +1.95.0 build --locked --release -j 4 @featureArgs
    if ($LASTEXITCODE -ne 0) { throw "Cargo exited with $LASTEXITCODE" }
    Copy-Item -LiteralPath 'target\release\rust-ninfer.exe' -Destination $executable -Force
    Get-FileHash -LiteralPath $executable -Algorithm SHA256
} finally {
    Pop-Location
}
