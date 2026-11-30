[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Model,
    [int]$Device = 0,
    [ValidateRange(1,65535)][int]$Port = 18090,
    [ValidateRange(1,262144)][int]$Context = 262144,
    [ValidateRange(1,8)][int]$Workers = 1,
    [switch]$DFlash2,
    [string]$DraftModel,
    [switch]$NoCudaGraph
)
$ErrorActionPreference = 'Stop'
$executable = if ($DFlash2) { 'rust-ninfer-tensor-decode.exe' } else { 'rust-ninfer.exe' }
$enginePath = Join-Path $PSScriptRoot $executable
if (-not (Test-Path -LiteralPath $enginePath -PathType Leaf)) {
    throw "Build $executable before starting the server."
}
$modelPath = (Resolve-Path -LiteralPath $Model).Path
$engineArgs = @(
    $modelPath, '--host', '127.0.0.1', '--port', $Port,
    '--device', $Device, '--max-context', $Context, '--kv-capacity', ($Context * $Workers),
    '--max-concurrency', $Workers, '--kv-dtype', 'nvfp4', '--prefill-chunk', '8192',
    '--lm-head-draft', '--vision',
    '--host-state-slots', '4', '--device-state-slots', '1',
    '--execution-host-kv-mib', '4096', '--preserve-thinking'
)
if ($DFlash2) {
    if (-not $DraftModel) { throw 'DFlash2 requires -DraftModel with the compatible draft container.' }
    $engineArgs += @('--host-kv-mib', '10240', '--max-shared-prefixes', '4')
    $engineArgs += @('--spec', 'dflash2', '--draft-tokens', '7', '--draft-model', (Resolve-Path -LiteralPath $DraftModel).Path)
} else {
    $engineArgs += @('--host-kv-mib', '4096')
    $engineArgs += @('--spec', 'mtp', '--draft-tokens', '4')
}
if ($NoCudaGraph) { $engineArgs += '--no-cuda-graph' }
& $enginePath @engineArgs
exit $LASTEXITCODE
