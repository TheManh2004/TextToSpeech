# Tạo môi trường ảo và cài thư viện.
#   .\setup.ps1            -> PyTorch bản CPU (máy hiện tại: AMD RX 580, không có CUDA)
#   .\setup.ps1 -Cuda      -> PyTorch bản CUDA 12.4 (máy có GPU NVIDIA)
param([switch]$Cuda)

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
