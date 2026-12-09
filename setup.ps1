# Tạo môi trường ảo và cài thư viện. Mặc định tự nhận GPU của máy:
#   powershell -ExecutionPolicy Bypass -File setup.ps1            -> tự nhận: GPU NVIDIA -> torch CUDA (kho theo driver)
#                                      GPU AMD    -> .venv (CPU) + .venv-dml (train bằng DirectML)
#                                      không có  -> torch CPU
#   powershell -ExecutionPolicy Bypass -File setup.ps1 -Cuda      -> ép PyTorch bản CUDA (kho cu1xx chọn theo driver)
#   powershell -ExecutionPolicy Bypass -File setup.ps1 -Cpu       -> ép PyTorch bản CPU
#   powershell -ExecutionPolicy Bypass -File setup.ps1 -DirectML  -> chỉ tạo môi trường RIÊNG .venv-dml: torch 2.4.1 + torch-directml (GPU AMD)
#                             chỉ dùng để train; prepare_dataset/inference vẫn chạy bằng .venv
param([switch]$Cuda, [switch]$Cpu, [switch]$DirectML)

function Get-GpuKind {
    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($smi) {
        & nvidia-smi -L *> $null
        if ($LASTEXITCODE -eq 0) { return "nvidia" }
    }
    $names = @(Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue | ForEach-Object { $_.Name })
    if ($names -match "NVIDIA") { return "nvidia" }   # có card nhưng chưa cài driver/nvidia-smi
    if ($names -match "AMD|Radeon") { return "amd" }
    return "none"
}

function Install-Dml {
    if (-not (Test-Path .venv-dml)) { py -3.12 -m venv .venv-dml }
    $py = ".\.venv-dml\Scripts\python.exe"
    & $py -m pip install --upgrade pip
    & $py -m pip install -r requirements-dml.txt
    & $py -c "import torch_directml as d; print('DirectML:', d.device_name(0))"
}

# Kho wheel CUDA mới nhất mà driver của máy chạy được. Mỗi kho chỉ có torch tới một phiên bản nhất định
# (vd cu124 dừng ở torch 2.6), nên cần chọn kho mới nhất có thể.
function Get-CudaWheel {
    $line = (& nvidia-smi 2>$null) -match "CUDA (UMD )?Version" | Select-Object -First 1
    if ($line -match "CUDA (UMD )?Version:\s*(\d+)\.(\d+)") {
        $v = [int]$Matches[2] * 10 + [int]$Matches[3]
        foreach ($w in @(132, 130, 128, 126)) { if ($v -ge $w) { return "cu$w" } }
    }
    return "cu124"
}

function Install-Main([bool]$useCuda) {
    if (-not (Test-Path .venv)) { python -m venv .venv }
    $py = ".\.venv\Scripts\python.exe"
    & $py -m pip install --upgrade pip

    # pip coi "torch" đã cài là đủ, kể cả khi sai bản (CPU vs CUDA) -> gỡ bản sai trước
    $built = & $py -c "import torch; print('cuda' if torch.version.cuda else 'cpu')" 2>$null
    $want = if ($useCuda) { "cuda" } else { "cpu" }
    if ($built -and $built -ne $want) {
        Write-Host "torch đang là bản $built, cần bản $want -> cài lại"
        & $py -m pip uninstall -y torch torchaudio
    }
    $flavor = if ($useCuda) { Get-CudaWheel } else { "cpu" }
    Write-Host "Cài torch bản: $flavor"
    & $py -m pip install torch torchaudio --index-url "https://download.pytorch.org/whl/$flavor"
    & $py -m pip install -r requirements.txt

    if (-not (Test-Path .env)) { Copy-Item .env.example .env }
    & $py scripts\check_env.py
}

if ($DirectML) { Install-Dml; exit }
if ($Cuda) { Install-Main $true; exit }
if ($Cpu) { Install-Main $false; exit }

$gpu = Get-GpuKind
Write-Host "GPU phát hiện: $gpu"
switch ($gpu) {
    "nvidia" { Install-Main $true }
    "amd" {
        Install-Main $false
        Install-Dml
        Write-Host "`nTrain bằng GPU AMD (Git Bash): .venv-dml/Scripts/python.exe scripts/train.py"
    }
    default { Install-Main $false }
}
