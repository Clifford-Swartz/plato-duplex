#Requires -Version 5.1
<#
.SYNOPSIS
  One-command Windows 11 installer for JAC 80 ms Full-Duplex Voice (Plato-v3-Duplex + 500 tok/s Gear-2).
  Run in PowerShell:
    irm https://raw.githubusercontent.com/Clifford-Swartz/plato-duplex/main/install_windows.ps1 | iex
#>

$ErrorActionPreference = "Stop"

$VoiceRoot  = if ($env:JAC_VOICE_ROOT) { $env:JAC_VOICE_ROOT } else { Join-Path $HOME ".jac\voice" }
$BinDir     = Join-Path $VoiceRoot "bin"
$ModelsDir  = Join-Path $VoiceRoot "models"
$RepoDir    = Join-Path $VoiceRoot "plato-duplex"
$VenvDir    = Join-Path $VoiceRoot "venv"
$VenvPy     = Join-Path $VenvDir "Scripts\python.exe"

Write-Host ""
Write-Host "=== JAC Full-Duplex Voice (Plato-v3-Duplex) Windows Installer ===" -ForegroundColor Cyan

# 1. Check GPU & RAM
$osInfo = Get-CimInstance Win32_OperatingSystem
$ramGb  = [math]::Round($osInfo.TotalVisibleMemorySize / 1MB, 1)
Write-Host "System RAM : $ramGb GB"

$nvidiaSmi = Get-Command "nvidia-smi" -ErrorAction SilentlyContinue
if (-not $nvidiaSmi -and (Test-Path "C:\Windows\System32\nvidia-smi.exe")) {
    $nvidiaSmi = "C:\Windows\System32\nvidia-smi.exe"
}

$HasCuda = $false
if ($nvidiaSmi) {
    $gpuLine = (& $nvidiaSmi --query-gpu=name,memory.total --format=csv,noheader,nounits | Select-Object -First 1).Trim()
    $parts   = $gpuLine -split ","
    $GpuName = $parts[0].Trim()
    $VramMb  = [int][double]$parts[1].Trim()
    $HasCuda = $true
    Write-Host "NVIDIA GPU : $GpuName ($VramMb MiB VRAM)" -ForegroundColor Green
    if ($VramMb -lt 22000) {
        Write-Warning "Plato-v3-Duplex (35B MoE + Nemotron 0.6B + DFlash2) expects ~20-24 GB VRAM (RTX 3090 / 4090 / 5090). Detected $VramMb MiB."
    }
} else {
    Write-Warning "nvidia-smi not found. If you have an AMD Radeon RX 7900 XTX (24 GB) on Windows, compile qwen4_fast_iq_hip.exe via build_hip_windows.bat in qwen4-radeon-500-tok-sec and copy it into $BinDir."
}

if ($ramGb -lt 28) {
    Write-Warning "32 GB+ System RAM is recommended (the 11 GB Per-Layer Embedding shard streams from system RAM)."
}

New-Item -ItemType Directory -Force -Path $BinDir, $ModelsDir | Out-Null

# 2. Ensure Git & Python 3.11/3.12
if (-not (Get-Command "git" -ErrorAction SilentlyContinue)) {
    throw "git not found on PATH. Install Git for Windows first (`winget install Git.Git`)."
}

$SysPy = $null
foreach ($cand in @("py -3.12", "py -3.11", "python")) {
    try {
        $ver = Invoke-Expression "$cand -c `"import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')`"" 2>$null
        if ($ver -in @("3.11", "3.12")) {
            $SysPy = $cand
            break
        }
    } catch {}
}
if (-not $SysPy) {
    throw "Python 3.11 or 3.12 not found. Install via: winget install Python.Python.3.12"
}
Write-Host "Using Python launcher: $SysPy"

# 3. Clone or update Clifford-Swartz/plato-duplex
if (Test-Path (Join-Path $RepoDir ".git")) {
    Write-Host "[1/5] Updating plato-duplex repository..." -ForegroundColor Cyan
    git -C $RepoDir pull --ff-only
} else {
    Write-Host "[1/5] Cloning Clifford-Swartz/plato-duplex -> $RepoDir ..." -ForegroundColor Cyan
    git clone https://github.com/Clifford-Swartz/plato-duplex.git $RepoDir
}

# 4. Create venv & install Windows-safe wheels (zero C++ build tools required!)
if (-not (Test-Path $VenvPy)) {
    Write-Host "[2/5] Creating Python venv at $VenvDir ..." -ForegroundColor Cyan
    Invoke-Expression "$SysPy -m venv `"$VenvDir`""
}

Write-Host "[3/5] Installing PyTorch + Windows-safe voice dependencies (no C++ compiler needed)..." -ForegroundColor Cyan
& $VenvPy -m pip install --upgrade pip wheel setuptools
if ($HasCuda) {
    & $VenvPy -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
} else {
    & $VenvPy -m pip install torch torchaudio
}
# Install pure-Python NeMo encoder dependencies + --no-deps nemo_toolkit so Windows never tries to compile kaldi/youtokentome
& $VenvPy -m pip install `
    "huggingface_hub[hf_xet]>=0.29" `
    "transformers>=4.48" `
    safetensors sentencepiece protobuf PyYAML `
    omegaconf hydra-core "lightning>=2.2" torchmetrics `
    librosa soundfile sounddevice scipy soxr einops `
    braceexpand webdataset lhotse fiddle wrapt cloudpickle ruamel.yaml wget `
    kokoro-onnx faster-whisper
& $VenvPy -m pip install --no-deps "nemo_toolkit>=2.0.0"

# 5. Download prebuilt Windows CUDA qwen4_fast_iq.exe (+ bundled CUDA 12.8 DLLs)
if ($HasCuda -and -not (Test-Path (Join-Path $BinDir "qwen4_fast_iq.exe"))) {
    Write-Host "[4/5] Downloading prebuilt qwen4_fast_iq.exe (CUDA sm_86/89/120)..." -ForegroundColor Cyan
    $ZipUrl  = "https://github.com/Clifford-Swartz/qwen4-radeon-500-tok-sec/releases/latest/download/qwen4_fast-windows-cuda-x86_64.zip"
    $ZipPath = Join-Path $VoiceRoot "qwen4_fast-windows-cuda-x86_64.zip"
    Invoke-WebRequest -Uri $ZipUrl -OutFile $ZipPath
    Expand-Archive -Path $ZipPath -DestinationPath $BinDir -Force
    Remove-Item $ZipPath -Force
} else {
    Write-Host "[4/5] Engine binary step skipped or already present in $BinDir" -ForegroundColor Cyan
}

# 6. Download weights from Hugging Face (smoothovalrock/Qwen4-35B-A3B-Plato-v3-Duplex + PLE shard)
Write-Host "[5/5] Downloading Plato-v3-Duplex weights from Hugging Face (~29.5 GB total, resumable)..." -ForegroundColor Cyan
& $VenvPy (Join-Path $RepoDir "scripts\download_voice_bundle.py") --dest $ModelsDir

# Optional: fetch latest JAC-Windows-x64.exe onto Desktop if not present
$JacDesktopExe = Join-Path ([Environment]::GetFolderPath("Desktop")) "JAC-Windows-x64.exe"
if (-not (Test-Path $JacDesktopExe)) {
    try {
        Write-Host "Downloading latest JAC-Windows-x64.exe to Desktop..." -ForegroundColor Cyan
        Invoke-WebRequest -Uri "https://github.com/Clifford-Swartz/jac-rs/releases/latest/download/JAC-Windows-x64.exe" -OutFile $JacDesktopExe
    } catch {
        Write-Warning "Could not download JAC-Windows-x64.exe automatically; grab it from https://github.com/Clifford-Swartz/jac-rs/releases/latest"
    }
}

Write-Host ""
Write-Host "=== Setup Complete! ===" -ForegroundColor Green
Write-Host "1. Optional offline smoke test (no mic needed):"
Write-Host "   `"$VenvPy`" `"$RepoDir\scripts\run_hip_duplex.py`" --wav `"$RepoDir\demos\demo1_qa_bargein_stereo.wav`" --max-frames 80"
Write-Host "2. Launch JAC-Windows-x64.exe and click the Microphone icon in the chat composer!"
