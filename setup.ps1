# Tạo môi trường ảo và cài thư viện.
#   .\setup.ps1            -> PyTorch bản CPU (máy hiện tại: AMD RX 580, không có CUDA)
#   .\setup.ps1 -Cuda      -> PyTorch bản CUDA 12.4 (máy có GPU NVIDIA)
#   .\setup.ps1 -DirectML  -> môi trường RIÊNG .venv-dml: torch 2.4.1 + torch-directml (GPU AMD)
#                             chỉ dùng để train; prepare_dataset/inference vẫn chạy bằng .venv
param([switch]$Cuda, [switch]$DirectML)

if ($DirectML) {
    if (-not (Test-Path .venv-dml)) { py -3.12 -m venv .venv-dml }
    $py = ".\.venv-dml\Scripts\python.exe"
    & $py -m pip install --upgrade pip
    & $py -m pip install -r requirements-dml.txt
    & $py -c "import torch_directml as d; print('DirectML:', d.device_name(0))"
    exit
}

if (-not (Test-Path .venv)) { python -m venv .venv }
$py = ".\.venv\Scripts\python.exe"

& $py -m pip install --upgrade pip
if ($Cuda) {
    & $py -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
} else {
    & $py -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
}
& $py -m pip install -r requirements.txt

if (-not (Test-Path .env)) { Copy-Item .env.example .env }
& $py scripts\check_env.py
