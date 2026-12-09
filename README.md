# Text-to-Speech — fine-tune SpeechT5 bằng Hugging Face

Fine-tune `microsoft/speecht5_tts` cho giọng/ngôn ngữ của bạn (có hỗ trợ tiếng Việt: tự thêm các ký tự có dấu vào tokenizer).

## Cấu trúc thư mục

```
TextToSpeech/
├── configs/train_config.yaml   # toàn bộ cấu hình: model, dữ liệu, tham số train
├── data/
│   ├── raw/                    # dữ liệu gốc của bạn: wavs/ + metadata.csv
│   └── processed/              # dataset đã xử lý + processor (tokenizer đã mở rộng)
├── models/
│   ├── pretrained/             # model tải từ Hugging Face
│   └── finetuned/<run_name>/   # checkpoint + final/
├── outputs/samples/            # audio sinh ra
├── logs/                       # tensorboard
├── notebooks/                  # thử nghiệm
├── scripts/
│   ├── check_env.py            # kiểm tra môi trường
│   ├── download_model.py       # 1. tải model
│   ├── prepare_dataset.py      # 2. tiền xử lý dữ liệu
│   ├── train.py                # 3. fine-tune
│   └── inference.py            # 4. sinh giọng nói
├── src/tts/                    # code dùng chung (config, text, collator, speaker...)
├── requirements.txt
└── setup.ps1
```

## Cài đặt

```powershell
.\setup.ps1          # tự nhận GPU: NVIDIA -> torch CUDA; AMD -> .venv (CPU) + .venv-dml; không có -> CPU
.\setup.ps1 -Cuda    # ép bản CUDA   (-Cpu: ép bản CPU, -DirectML: chỉ tạo .venv-dml)
.\.venv\Scripts\Activate.ps1
```

Nếu `.venv` đã có torch sai bản (vd bản CPU trên máy có GPU NVIDIA), chạy lại `.\setup.ps1`: script sẽ gỡ bản sai và cài lại bản đúng.

Batch size tự chọn theo máy (`per_device_train_batch_size: auto`): với CUDA thì chọn theo VRAM, còn `gradient_accumulation_steps`
tự tính để batch hiệu dụng luôn bằng `effective_batch_size`. Nhờ vậy kết quả train giống nhau trên mọi máy, chỉ khác tốc độ.
Dòng `Batch: ...` khi bắt đầu train cho biết giá trị đã chọn.

Điền `HF_TOKEN` vào `.env` nếu cần tải model/dataset private hoặc push model lên Hub.

## Quy trình

```powershell
python scripts/download_model.py                 # 1. tải model về models/pretrained/
# 2. chép dữ liệu vào data/raw/ (xem data/raw/README.md)
python scripts/prepare_dataset.py                # 3. tiền xử lý dữ liệu
python scripts/train.py                          # 4. train (--resume để train tiếp)
tensorboard --logdir logs                        #    theo dõi loss
python scripts/inference.py --text "Xin chào, tôi là trợ lý ảo."
python scripts/inference.py --text "..." --speaker-wav path\to\giong_mau.wav
```

## Train nhiều lần

`max_steps` là **tổng số bước muốn đạt**, không phải số bước train thêm.

| Tình huống | Làm gì |
|---|---|
| Đang train, muốn nghỉ rồi mai làm tiếp | Nhấn `Ctrl+C`: checkpoint được lưu tại bước hiện tại và đẩy lên Hub. Hôm sau chạy `python scripts/train.py --resume`. Không sửa config hay dữ liệu ở giữa hai lần. |
| Đã train xong, muốn train thêm trên **cùng dữ liệu** | Tăng `max_steps` (vd 300 → 600) rồi chạy `python scripts/train.py --resume`. |
| Muốn train với **dữ liệu mới hoặc nhiều hơn** | 1. Đặt `model.init_from: models/finetuned/<run cũ>/final` (nếu thư mục này không có, vd máy vừa clone, thì tự train từ model gốc). 2. Đổi `training.run_name` sang tên mới (vd `speecht5_vi_v2`) để giữ lại model cũ. 3. Sửa phần `data` (vd `max_samples: 1000`). 4. Chạy `prepare_dataset.py` rồi `train.py` (**không** dùng `--resume`). |

## Train bằng GPU AMD (DirectML) hoặc CPU

Chọn thiết bị bằng `training.device` trong config (`auto | cpu | cuda | dml`) hoặc tham số `--device`.

```powershell
.\setup.ps1 -DirectML                                                   # tạo .venv-dml (một lần)
.\.venv-dml\Scripts\python.exe scripts\train.py --device dml            # train trên GPU AMD
.\.venv\Scripts\python.exe scripts\train.py --device cpu                # train trên CPU
# So sánh tốc độ: chạy N bước, không eval/không lưu
.\.venv\Scripts\python.exe scripts\train.py --device cpu --bench 10
.\.venv-dml\Scripts\python.exe scripts\train.py --device dml --bench 10
```

- `.venv-dml` ghim `torch 2.4.1` + `torch-directml 0.2.5` (cùng bộ với Vin-project). Môi trường này chỉ dùng để train.
  `prepare_dataset.py` và `inference.py` vẫn chạy bằng `.venv`.
- Mọi thiết bị (CPU, CUDA, DirectML) dùng chung vòng train `src/tts/manual_trainer.py` (HF Trainer không chạy
  được trên DirectML), nên checkpoint **dùng chung được giữa các máy**: xem phần "Train luân phiên trên 2 máy".
- Máy có cả GPU NVIDIA và GPU tích hợp AMD (laptop): `setup.ps1` ưu tiên NVIDIA.
- Đã đo trên RX 580 (batch 4 × 2): DML khoảng **4,7 giây/bước**, CPU khoảng **17,5 giây/bước**.

## Train luân phiên trên 2 máy (vd PC RX 580 ↔ laptop RTX 3050)

Git đồng bộ **code và config**. **Checkpoint, model và dữ liệu đã xử lý** được đồng bộ qua một repo **private**
trên Hugging Face Hub (`<tài khoản>/tts-train-sync`, cấu hình ở mục `sync` trong config). Mỗi máy cần `HF_TOKEN` có quyền **write** trong `.env`.

```powershell
python scripts/train.py --resume     # Hub có checkpoint mới hơn -> tự tải về rồi train tiếp
# ... Ctrl+C bất cứ lúc nào: lưu checkpoint tại bước hiện tại rồi tự đẩy lên Hub
python scripts/sync.py status        # xem checkpoint mới nhất ở máy này và trên Hub
python scripts/sync.py push          # đẩy tay (vd lần đẩy tự động bị lỗi mạng)
python scripts/sync.py pull          # tải tay (vd chỉ để inference bằng final/)
```

Trên Hub, mỗi `run_name` có một thư mục riêng:

| Thư mục | Nội dung |
|---|---|
| `<run>/checkpoint-N/` | checkpoint **mới nhất** và checkpoint **best** (mỗi cái khoảng 1,7 GB, gồm trọng số, optimizer và vị trí dữ liệu) |
| `<run>/final/` | model để inference (bằng checkpoint best) |
| `<run>/processed/` | `data/processed` của run: dataset, tokenizer, speaker embedding |

**Dữ liệu:** dữ liệu gốc lấy từ Hub (`data.source: hub`), nên không cần đồng bộ. `data/processed` được đồng bộ **theo từng run**,
nên máy kia không cần chạy `prepare_dataset.py` và tokenizer luôn khớp với checkpoint. Khi đổi dữ liệu thì đổi `run_name`,
để run cũ trên Hub không bị ghi đè. Nếu dùng `data.source: local` (file wav của bạn), thư mục `data/raw` chỉ có ở máy đã chép vào;
máy kia không cần nó khi train tiếp, vì `processed` đã có trên Hub.

Thiết bị và batch size đều để `auto`, còn batch hiệu dụng giống nhau, nên **không phải sửa config theo từng máy**.
Train tiếp đúng mẫu dữ liệu nơi máy trước dừng, kể cả khi batch size khác nhau.

Quy tắc:
- Mỗi lần chỉ để **một máy** train một run. Code sẽ không cho đẩy nếu Hub đã có checkpoint mới hơn máy hiện tại.
- Chạy `train.py` **không** có `--resume` mà run đã có checkpoint (ở máy này hoặc trên Hub) thì code dừng lại, tránh ghi đè. Muốn train run mới thì đổi `run_name`.
- Tắt đồng bộ cho một lần chạy: thêm `--no-sync`.

## Lưu ý về phần cứng

Máy này dùng GPU AMD RX 580: không có CUDA. Dùng DirectML như trên, hoặc CPU (chậm). Khi train dài, có thể dùng:

- **Google Colab / Kaggle** (GPU T4 miễn phí): upload cả thư mục, chạy `pip install torch torchaudio -r requirements.txt`, rồi chạy các script như trên. `fp16: auto` sẽ tự bật.
- Batch tự chọn theo VRAM (`auto`). Nếu vẫn bị hết VRAM, ghi số cụ thể nhỏ hơn cho `per_device_train_batch_size`
  (accumulation vẫn tự tính lại để giữ nguyên batch hiệu dụng).

## Mẹo

- Muốn đổi model hoặc dataset, chỉ cần sửa `configs/train_config.yaml`.
- Dữ liệu càng sạch thì giọng càng tốt: một người nói, không nhạc nền, transcript khớp chính xác với audio.
- SpeechT5 gốc được train bằng tiếng Anh. Với tiếng Việt, nên có từ 5 giờ dữ liệu và train từ 4000 bước trở lên.
