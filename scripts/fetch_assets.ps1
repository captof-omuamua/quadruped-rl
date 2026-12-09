# Sparse-clone only the Unitree Go1 folder from MuJoCo Menagerie (Windows PowerShell).
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$dest = Join-Path $root "third_party/mujoco_menagerie"
if (Test-Path (Join-Path $dest "unitree_go1")) { Write-Host "already present"; exit 0 }
New-Item -ItemType Directory -Force (Join-Path $root "third_party") | Out-Null
git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie $dest
git -C $dest sparse-checkout set unitree_go1
