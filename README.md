# Korean Convenience Store Packaging Classification (2-Block vs. 3-Block CNN)

An explainable PyTorch image classification project that classifies Korean convenience store product packaging into **3 broad categories** (`beverages`, `ramyeon_cups`, `snack_bags`) and compares a 2-block CNN (`TwoBlockCNN`) against a 3-block CNN (`ThreeBlockCNN`).

## Why This Project Is Structured This Way
Full convenience store shelf images often include multiple items and busy backgrounds. To keep the classification task clean and easy to interpret:
- **Object cropping**: Each labeled product bounding box is cropped out into `data/extracted/` before training.
- **Category grouping**: 9 raw store products are grouped into 3 packaging categories (`beverages`, `ramyeon_cups`, `snack_bags`).
- **Controlled architecture comparison**: `TwoBlockCNN` and `ThreeBlockCNN` share the same `128x128` input pipeline, optimizer, and 8-epoch training setup so we can see how adding a third convolutional block affects accuracy and visual focus.
- **Explainability**: Gradient-based focus maps show which pixels strongly influence each model's prediction.

## Dataset & Class Mapping
Source: Roboflow Universe (`convenience-store-product-model`, version 25) across `train`, `valid`, and `test` splits.

- **`beverages`**: `Cocacola`, `Powerade`, `sprite` (bottles and cans)
- **`ramyeon_cups`**: `JinRamen`, `Jjapagheti`, `SinRamen` (cup and bowl noodles)
- **`snack_bags`**: `Choco Heim`, `potatochip`, `saeukkang hot` (snack bags and boxes)

## Project Structure
- `src/extract_products.py` — Crops bounding boxes into `data/extracted/<split>/<category>/`
- `src/dataset.py` — Resizes images to `128x128`, applies transforms, and creates `DataLoader`s
- `src/models.py` — Defines `TwoBlockCNN` (`3 -> 32 -> 64` channels) and `ThreeBlockCNN` (`3 -> 32 -> 64 -> 128` channels)
- `src/train.py` — Trains both models for 8 epochs, saves best weights to `outputs/`, and prints validation/test accuracy
- `src/explain.py` — Computes normalized pixel-gradient focus maps for visual comparison
- `README.md` — Project overview, mapping, results, and run instructions

## Results & Explainability Takeaways
- **`TwoBlockCNN`**: Best validation accuracy `0.8628` (`86.28%`), test accuracy `0.8242` (`82.42%`)
- **`ThreeBlockCNN`**: Best validation accuracy `0.9690` (`96.90%`), test accuracy `0.9424` (`94.24%`)
- **Depth & focus**: Adding a third convolutional block raised test accuracy by **+11.82 percentage points** and concentrated focus maps more tightly around packaging edges and features compared to broader background activation in `TwoBlockCNN`.

## How to Run
```bash
python -m src.extract_products
python -m src.dataset
python -m src.models
python -m src.train
```
