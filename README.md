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
.\setup.ps1          # CPU
.\setup.ps1 -Cuda    # máy có GPU NVIDIA
.\.venv\Scripts\Activate.ps1
```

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
| Đang train, muốn nghỉ rồi mai làm tiếp | Đợi dòng `Saving model checkpoint ...` xuất hiện rồi nhấn `Ctrl+C`. Hôm sau chạy `python scripts/train.py --resume`. Không sửa config hay dữ liệu ở giữa hai lần. |
| Đã train xong, muốn train thêm trên **cùng dữ liệu** | Tăng `max_steps` (vd 300 → 600) rồi chạy `python scripts/train.py --resume`. |
| Muốn train với **dữ liệu mới hoặc nhiều hơn** | 1. Đặt `model.init_from: models/finetuned/<run cũ>/final`. 2. Đổi `training.run_name` sang tên mới (vd `speecht5_vi_v2`) để giữ lại model cũ. 3. Sửa phần `data` (vd `max_samples: 1000`). 4. Chạy `prepare_dataset.py` rồi `train.py` (**không** dùng `--resume`). |

## Lưu ý về phần cứng

Máy này dùng GPU AMD RX 580: PyTorch trên Windows không dùng được GPU này (không có CUDA),
nên train sẽ chạy trên CPU, rất chậm. CPU hợp để chạy thử; khi train thật, nên dùng:

- **Google Colab / Kaggle** (GPU T4 miễn phí): upload cả thư mục, chạy `pip install torch torchaudio -r requirements.txt`, rồi chạy các script như trên. `fp16: auto` sẽ tự bật.
- Với GPU khoảng 16 GB, cấu hình mặc định (batch 4 × accumulation 8) là ổn. Nếu bị hết VRAM, giảm `per_device_train_batch_size`.

## Mẹo

- Muốn đổi model hoặc dataset, chỉ cần sửa `configs/train_config.yaml`.
- Dữ liệu càng sạch thì giọng càng tốt: một người nói, không nhạc nền, transcript khớp chính xác với audio.
- SpeechT5 gốc được train bằng tiếng Anh. Với tiếng Việt, nên có từ 5 giờ dữ liệu và train từ 4000 bước trở lên.
