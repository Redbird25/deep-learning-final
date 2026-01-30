# Fruit/Vegetable Quality System (Two-Stage YOLO)

## Setup (CUDA Torch)
```
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## Gemini LLM
Set API key before запуск:
```
setx GEMINI_API_KEY "YOUR_KEY"
```

## Train detection model (finetune)
```
python scripts/train_detect.py --data data/external/Fruits-detection/data.yaml --model yolov8s.pt --imgsz 768 --epochs 120 --batch 16 --patience 25 --device 0
```

## Train detection model (from scratch)
```
python scripts/train_detect.py --data data/external/Fruits-detection/data.yaml --model yolov8s.yaml --imgsz 768 --epochs 120 --batch 16 --patience 25 --device 0
```

## Train quality classifier (finetune)
```
python scripts/train_quality_cls.py --data data/cls_dataset_template --model yolo11n-cls.pt --imgsz 320 --epochs 80 --batch 16 --patience 10 --device 0
```

## Train quality classifier (from scratch)
```
python scripts/train_quality_cls.py --data data/cls_dataset_template --model yolo11n-cls.yaml --imgsz 320 --epochs 80 --batch 16 --patience 10 --device 0
```

## Export to ONNX
```
python scripts/export_detect.py --model runs/detect/fruitveg_det_s/weights/best.pt --imgsz 768
python scripts/export_cls.py --model runs/cls/quality_cls/weights/best.pt --imgsz 320
```

## Configure models
Update `config.yaml`:
- `paths.detect_model`
- `paths.cls_model`

## Run Streamlit app
```
streamlit run app.py
```

## Run folder inference
```
python scripts/run_folder_infer.py --input path/to/images --output runs/infer
```

## Preset inference on a folder
```
python scripts/run_preset_infer.py --input path/to/images --output runs/infer_balanced --preset balanced
python scripts/run_preset_infer.py --input path/to/images --output runs/infer_recall_plus --preset recall+
python scripts/run_preset_infer.py --input path/to/images --output runs/infer_recall_plus_plus --preset recall++
```

## Extract frames from video
```
python scripts/extract_frames.py --input data/raw_videos --output data/frames --every-n 15 --max-frames 1000
```
