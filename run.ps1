param(
    [string]$Device = "cuda:0",
    [string]$Output = "artifacts/match.json",
    [int]$Seed = 0
)

$ErrorActionPreference = "Stop"
$OutputDirectory = Split-Path -Parent $Output
if ($OutputDirectory) {
    New-Item -ItemType Directory -Force -Path $OutputDirectory | Out-Null
}
New-Item -ItemType Directory -Force -Path "artifacts" | Out-Null

python -c "import torch; assert torch.cuda.is_available(), 'CUDA-enabled PyTorch GPU not found'; print(torch.cuda.get_device_name(0))"
if ($LASTEXITCODE -ne 0) {
    throw "Install a CUDA-enabled PyTorch build and confirm the NVIDIA driver is available."
}

python game.py --device $Device --output $Output --seed $Seed 2>&1 | Tee-Object -FilePath "artifacts/run.log"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
