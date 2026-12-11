# Shrimp Detection – Unified YOLO Dataset

Một lớp duy nhất (`shrimp`), định dạng YOLO, gộp từ 3 nguồn:

| Prefix | Nguồn | Ghi chú |
|---|---|---|
| `rfv5_` | Roboflow `mabor/shrimp-datasets` v5 (CC BY 4.0) | gốc 1 lớp |
| `rfdet_` | Roboflow `gwyneth-sigua/shrimp-detection-nsmo0` v2 (CC BY 4.0) | 5 lớp gốc gộp thành `shrimp` |
| `bt_` | Black tiger prawn COCO (fold 1) | bbox COCO chuyển sang YOLO; 10% train tách làm val |

## Cấu trúc
```
data/{train,val,test}/{images,labels}
data/data.yaml
scripts/build_dataset.py   # tái tạo dataset từ dữ liệu gốc
```
Ảnh được lưu qua Git LFS (`git lfs install` trước khi clone).

## Train
```
pip install ultralytics
yolo detect train data=data/data.yaml model=yolo11n.pt epochs=100 imgsz=640
```
