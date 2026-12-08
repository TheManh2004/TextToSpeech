# Dữ liệu huấn luyện

Đặt file audio vào `wavs/` và tạo `metadata.csv` (UTF-8) với định dạng:

```
file_name|text
0001.wav|Xin chào các bạn.
0002.wav|Hôm nay trời rất đẹp.
```

- Có thể bỏ đuôi `.wav` (kiểu LJSpeech: `0001|text`). Với file 3 cột, cột cuối được dùng.
- Audio: một người nói, ít tạp âm, mỗi câu dài 1–15 giây. Sample rate bất kỳ (tự resample về 16 kHz).
- Lượng dữ liệu nên có: tối thiểu khoảng 1 giờ, tốt hơn từ 5 giờ trở lên.
- Dùng dataset trên Hugging Face Hub: đặt `data.source: hub` và `data.hub_dataset` trong `configs/train_config.yaml`.
