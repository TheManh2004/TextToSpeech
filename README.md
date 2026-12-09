# Text-to-Speech — fine-tune SpeechT5 bằng Hugging Face

Fine-tune `microsoft/speecht5_tts` cho giọng/ngôn ngữ của bạn (có hỗ trợ tiếng Việt: tự thêm các ký tự có dấu vào tokenizer).

Mọi lệnh trong README chạy bằng **Git Bash**, đứng ở thư mục gốc của project. Script luôn chạy bằng Python trong venv
(`.venv/Scripts/python.exe` hoặc `.venv-dml/Scripts/python.exe`), **không** dùng `python` của hệ thống: Python hệ thống không có thư viện của project.

## Hai máy, hai run

| Máy        | GPU                        | Train bằng                                | Script khác (prepare, inference) | Batch tự chọn | Tốc độ đo được              |
| ---------- | -------------------------- | ----------------------------------------- | -------------------------------- | ------------- | --------------------------- |
| **PC**     | AMD RX 580 (không có CUDA) | `.venv-dml/Scripts/python.exe` (DirectML) | `.venv/Scripts/python.exe` (CPU) | 4 × 2         | ~4,7 giây/bước (CPU: ~17,5) |
| **Laptop** | NVIDIA RTX 3050 4 GB       | `.venv/Scripts/python.exe` (CUDA, fp16)   | `.venv/Scripts/python.exe`       | 2 × 4         | ~1,0 giây/bước              |

| Run                  | Config                                 | Bắt đầu từ                                      | Dữ liệu đã xử lý        |
| -------------------- | -------------------------------------- | ----------------------------------------------- | ----------------------- |
| `speecht5_vi_v2`     | `configs/train_config.yaml` (mặc định) | model v1 (`models/finetuned/speecht5_vi/final`) | `data/processed`        |
| `speecht5_vi_laptop` | `configs/train_laptop.yaml`            | model gốc `microsoft/speecht5_tts`              | `data/processed_laptop` |

Hai run độc lập với nhau. **Run nào cũng train tiếp được trên máy nào cũng được**, qua đồng bộ Hugging Face Hub (xem mục "Đổi máy").
Script nào cũng nhận `--config`. Không có `--config` thì dùng `configs/train_config.yaml` (run v2).

## Cấu trúc thư mục

```
TextToSpeech/
├── configs/
│   ├── train_config.yaml       # cấu hình chính: model, dữ liệu, tham số train, sync (run v2)
│   └── train_laptop.yaml       # run laptop: kế thừa train_config.yaml (extends:), chỉ ghi đè vài giá trị
├── data/
│   ├── raw/                    # dữ liệu gốc của bạn (khi data.source: local): wavs/ + metadata.csv
│   ├── processed/              # dataset đã xử lý + tokenizer + speaker embedding của run v2
│   └── processed_laptop/       # như trên, của run laptop
├── models/
│   ├── pretrained/             # model tải từ Hugging Face
│   └── finetuned/<run_name>/   # checkpoint-N/ + final/ + best.json
├── outputs/samples/            # audio sinh ra
├── logs/                       # tensorboard
├── scripts/
│   ├── check_env.py            # kiểm tra môi trường
│   ├── download_model.py       # tải model về máy (không bắt buộc)
│   ├── prepare_dataset.py      # tiền xử lý dữ liệu
│   ├── train.py                # fine-tune
│   ├── inference.py            # sinh giọng nói
│   └── sync.py                 # đồng bộ checkpoint với Hugging Face Hub (làm tay)
├── src/tts/                    # code dùng chung (config, trainer, hub_sync, text, collator, speaker...)
├── requirements.txt            # cho .venv
├── requirements-dml.txt        # cho .venv-dml (DirectML)
└── setup.ps1
```

## Cài đặt (làm một lần trên mỗi máy)

```bash
git clone https://github.com/TheManh2004/TextToSpeech.git && cd TextToSpeech
powershell -ExecutionPolicy Bypass -File setup.ps1      # tự nhận GPU và cài môi trường phù hợp
```

`setup.ps1` tự nhận GPU:

- **PC (AMD):** tạo `.venv` (torch CPU) và `.venv-dml` (torch 2.4.1 + torch-directml 0.2.5, chỉ dùng để train).
- **Laptop (NVIDIA):** tạo `.venv` với torch CUDA, chọn kho mới nhất mà driver chạy được (vd `cu132`). Máy có cả GPU NVIDIA và GPU tích hợp AMD thì script ưu tiên NVIDIA.
- Nếu `.venv` đã có torch sai bản (vd bản CPU trên máy có NVIDIA), chạy lại `setup.ps1`: script gỡ bản sai rồi cài bản đúng.
- Muốn ép kiểu cài: thêm `-Cuda`, `-Cpu` hoặc `-DirectML` vào cuối lệnh.

Sau đó điền vào `.env` một `HF_TOKEN` có quyền **write** (https://huggingface.co/settings/tokens). Token này **bắt buộc** khi bật
đồng bộ Hub (`sync.enabled: true`, mặc định).

## Lệnh trên PC (RX 580)

```bash
git pull                                                                              # lấy code mới trước khi train

# --- run v2 ---
.venv-dml/Scripts/python.exe scripts/train.py --resume                                # train tiếp (tự tải từ Hub nếu Hub mới hơn)
.venv-dml/Scripts/python.exe scripts/train.py --device dml --bench 10                 # đo tốc độ 10 bước (không lưu)

# --- run laptop (train tiếp trên PC) ---
.venv-dml/Scripts/python.exe scripts/train.py --config configs/train_laptop.yaml --resume

# --- chuẩn bị dữ liệu (chỉ khi bắt đầu run mới; .venv-dml không có speechbrain nên phải dùng .venv) ---
.venv/Scripts/python.exe scripts/prepare_dataset.py
.venv/Scripts/python.exe scripts/prepare_dataset.py --config configs/train_laptop.yaml

# --- nghe thử (chạy trên CPU) ---
.venv/Scripts/python.exe scripts/inference.py --text "Xin chào, tôi là trợ lý ảo."
.venv/Scripts/python.exe scripts/sync.py pull --config configs/train_laptop.yaml      # lấy final/ của run laptop về trước
.venv/Scripts/python.exe scripts/inference.py --config configs/train_laptop.yaml --text "Xin chào, tôi là trợ lý ảo."

# --- đồng bộ tay ---
.venv/Scripts/python.exe scripts/sync.py status                                       # thêm --config ... cho run laptop
.venv/Scripts/python.exe scripts/sync.py push
```

## Lệnh trên laptop (RTX 3050)

```bash
git pull                                                                              # lấy code mới trước khi train

# --- run laptop ---
.venv/Scripts/python.exe scripts/prepare_dataset.py --config configs/train_laptop.yaml   # chỉ lần đầu (hoặc lấy từ Hub bằng --resume)
.venv/Scripts/python.exe scripts/train.py --config configs/train_laptop.yaml             # lần đầu
.venv/Scripts/python.exe scripts/train.py --config configs/train_laptop.yaml --resume    # các lần sau
.venv/Scripts/python.exe scripts/train.py --config configs/train_laptop.yaml --device cuda --bench 10   # đo tốc độ

# --- run v2 (train tiếp trên laptop, sau khi PC đã đẩy checkpoint lên Hub) ---
.venv/Scripts/python.exe scripts/train.py --resume

# --- nghe thử (chạy trên GPU) ---
.venv/Scripts/python.exe scripts/inference.py --config configs/train_laptop.yaml --text "Xin chào, tôi là trợ lý ảo."
.venv/Scripts/python.exe scripts/inference.py --text "Xin chào."                     # run v2: cần final/ (sync.py pull trước)

# --- đồng bộ tay ---
.venv/Scripts/python.exe scripts/sync.py status --config configs/train_laptop.yaml
.venv/Scripts/python.exe scripts/sync.py push --config configs/train_laptop.yaml
```

Chung cho cả hai máy:

- `prepare_dataset.py` và `train.py` **phải dùng cùng `--config`**. Nếu lệch, dữ liệu sẽ bị ghi vào thư mục của run khác.
- File audio sinh ra nằm trong `outputs/samples/`. Đặt tên khác bằng `--out duong/dan.wav`. Muốn đổi giọng thì thêm `--speaker-wav giong_mau.wav`.
- Theo dõi loss: `.venv/Scripts/tensorboard.exe --logdir logs`.

## Đổi máy (train tiếp run đang dở ở máy kia)

1. **Máy đang train:** nhấn `Ctrl+C` **một lần**, rồi đợi đến khi thấy dòng `Đã đồng bộ: https://huggingface.co/...` thì mới đóng terminal.
   Code lưu checkpoint tại bước hiện tại rồi tự đẩy lên Hub. Nếu đã sửa code hay config, nhớ `git commit` và `git push`.
2. **Máy kia:** `git pull`, rồi chạy lệnh train của máy đó với **cùng `--config`** và thêm `--resume`.
   Code thấy Hub có checkpoint mới hơn thì tự tải checkpoint và dữ liệu đã xử lý về, rồi train tiếp đúng mẫu dữ liệu nơi máy trước dừng.

Code tự đẩy lên Hub khi train **dừng bình thường**: nhấn Ctrl+C một lần, hoặc train xong `max_steps`. Trong lúc train, cứ 200 bước
checkpoint được lưu **trên máy**, không đẩy lên Hub. Các trường hợp **không** tự đẩy: nhấn Ctrl+C lần hai, đóng terminal, tắt máy,
crash, mất mạng, hoặc chạy với `--no-sync` / `--bench`. Khi đó, đẩy checkpoint gần nhất lên bằng `scripts/sync.py push` (cùng `--config`).

Quy tắc:

- Mỗi lần chỉ để **một máy** train một run. Code không cho đẩy nếu Hub đã có checkpoint mới hơn máy hiện tại.
- Chạy `train.py` **không** có `--resume` mà run đã có checkpoint (ở máy này hoặc trên Hub) thì code dừng lại, tránh ghi đè.
  Muốn bắt đầu run mới thì đổi `training.run_name`.

## Train trên Colab / Kaggle

Dùng notebook [notebooks/train_cloud.ipynb](notebooks/train_cloud.ipynb), chạy được trên cả hai. Checkpoint đi qua cùng repo Hub
`<tài khoản>/tts-train-sync`, nên run nào cũng train xen kẽ được giữa PC, laptop, Colab và Kaggle.

1. **Máy nhà:** `git push` code và config (notebook clone từ GitHub, nhánh `BRANCH` trong notebook). Nếu run đang train ở máy nhà,
   dừng nó và để code đẩy lên Hub trước (mục "Đổi máy").
2. **Mở notebook:**
   - Colab: *File → Open notebook → GitHub*, dán link repo. Chọn *Runtime → T4 GPU*. Thêm secret `HF_TOKEN` (🔑, bật *Notebook access*).
   - Kaggle: *New Notebook → File → Import Notebook*. Chọn *Accelerator: GPU T4 x2* (không chọn P100), bật *Internet*,
     rồi thêm secret `HF_TOKEN` (*Add-ons → Secrets*).
3. Sửa `CONFIG` ở ô đầu, rồi chạy tất cả. Notebook tự cài thư viện, giữ nguyên torch có sẵn, rồi chạy
   `train.py --resume --push-every 1000`: tải checkpoint từ Hub, train, và **cứ thêm ~1000 bước lại đẩy lên Hub một lần**.

Vì sao cần `--push-every`: phiên Colab/Kaggle có thể bị ngắt bất cứ lúc nào, và khi đó code không kịp tự đẩy. Có cờ này,
bạn chỉ mất tối đa khoảng N bước. Mỗi lần đẩy khoảng 1,7–3,4 GB, nên đừng đặt N quá nhỏ. Trên máy nhà có thể đặt mặc định
bằng `sync.push_every_steps` trong config.

Lưu ý:

- **Giới hạn:** Colab miễn phí bị ngắt khi tab không hoạt động khoảng 90 phút, và tối đa khoảng 12 giờ một phiên. Kaggle cho 30 giờ GPU
  mỗi tuần, tối đa 12 giờ mỗi phiên. Kaggle có chế độ *Save Version → Save & Run All*, chạy nền **không cần mở trình duyệt**:
  phù hợp nhất để train lâu.
- T4 có 16 GB, nên batch tự chọn là 8 × accum 1, cùng batch hiệu dụng với các máy kia. Checkpoint vẫn dùng chung được.
- Mỗi lần đẩy để lại file cũ trong lịch sử repo Hub, nên dung lượng repo tăng dần. Nếu bị báo hết dung lượng, chạy trong Python:
  `HfApi().super_squash_history("<tài khoản>/tts-train-sync")` để xoá lịch sử.
- Chỉ để **một nơi** train một run tại một thời điểm.

## Đồng bộ qua Hugging Face Hub

Git đồng bộ **code và config**. **Checkpoint, model và dữ liệu đã xử lý** được đồng bộ qua repo **private** `<tài khoản>/tts-train-sync`
(đổi tên ở `sync.repo_id`, tắt hẳn bằng `sync.enabled: false`). Mỗi run có một thư mục riêng trên Hub:

| Thư mục trên Hub      | Nội dung                                                                                                            |
| --------------------- | ------------------------------------------------------------------------------------------------------------------- |
| `<run>/checkpoint-N/` | chỉ giữ checkpoint **mới nhất** và checkpoint **best** (mỗi cái khoảng 1,7 GB: trọng số, optimizer, vị trí dữ liệu) |
| `<run>/final/`        | model để inference (bằng checkpoint best)                                                                           |
| `<run>/processed/`    | dữ liệu đã xử lý của run: dataset, tokenizer, speaker embedding                                                     |

**Dữ liệu:** dữ liệu gốc lấy từ Hub (`data.source: hub`, 3000 mẫu đầu của `awghuku/infore25`), nên không cần đồng bộ.
Dữ liệu đã xử lý được đồng bộ **theo từng run**, nên máy kia không cần chạy `prepare_dataset.py`, và tokenizer luôn khớp với checkpoint.
Nếu tokenizer trên máy khác với tokenizer của checkpoint, `--resume` dừng lại và báo lỗi, thay vì âm thầm train sai.

Thiết bị (`training.device: auto`) và batch size (`auto`) tự chọn theo máy. Batch hiệu dụng (`effective_batch_size: 8`) giống nhau
trên mọi máy, nên số bước và learning rate khớp nhau và **không phải sửa config theo từng máy**. Mọi thiết bị dùng chung vòng train
`src/tts/manual_trainer.py`, nên checkpoint của máy này dùng được ở máy kia.

## Train nhiều lần

`max_steps` là **tổng số bước muốn đạt**, không phải số bước train thêm.

| Tình huống                                           | Làm gì                                                                                                                                                                                                                                                                                                                                                                                                 |
| ---------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Đang train, muốn nghỉ rồi làm tiếp                   | Nhấn `Ctrl+C` một lần (checkpoint được lưu và đẩy lên Hub). Lần sau chạy lệnh train của máy đó với `--resume`. Không sửa config hay dữ liệu ở giữa hai lần.                                                                                                                                                                                                                                            |
| Đã train xong, muốn train thêm trên **cùng dữ liệu** | Tăng `max_steps` (vd 2000 → 4000) trong config của run đó, rồi chạy lệnh train với `--resume`.                                                                                                                                                                                                                                                                                                         |
| Muốn train với **dữ liệu mới hoặc nhiều hơn**        | 1. Đặt `model.init_from: models/finetuned/<run cũ>/final`, hoặc `null` để bắt đầu từ model gốc. 2. Đổi `training.run_name` sang tên mới để giữ lại run cũ, cả trên máy lẫn trên Hub. 3. Sửa phần `data` (vd `max_samples`). 4. Chạy `prepare_dataset.py` rồi `train.py` (**không** dùng `--resume`). Nên tạo một file config mới kế thừa bằng `extends: train_config.yaml`, giống `train_laptop.yaml`. |

## Lưu ý

- Batch tự chọn theo VRAM. Nếu bị hết VRAM (`CUDA out of memory`), ghi số cụ thể nhỏ hơn cho `per_device_train_batch_size`;
  accumulation tự tính lại để giữ nguyên batch hiệu dụng.
- `.venv-dml` ghim `torch 2.4.1` + `torch-directml 0.2.5` (cùng bộ với Vin-project), và không có speechbrain.
  Vì vậy trên PC, `prepare_dataset.py` và `inference.py` chạy bằng `.venv`.
- Ngoài 2 máy trên, có thể train trên Google Colab / Kaggle: xem mục "Train trên Colab / Kaggle".
- Dữ liệu càng sạch thì giọng càng tốt: một người nói, không nhạc nền, transcript khớp chính xác với audio.
- SpeechT5 gốc được train bằng tiếng Anh. Với tiếng Việt, nên có từ 5 giờ dữ liệu và train từ 4000 bước trở lên.
