# deeplunpin

Self-learning chart-image AI system (Python, PyTorch, OpenCV, pytesseract, requests).

## Correct Project Structure

```text
project/
├── images/                  # input chart images for batch CLI
├── dataset/                 # optional external dataset root
├── uploads/                 # web upload temp files
├── model/                   # optional model artifacts root
├── web_app/
│   └── app.py               # root launcher wrapper
├── main.py                  # root launcher wrapper
├── trainer_cli.py           # root launcher wrapper
├── requirements.txt         # includes deepluning requirements
└── deepluning/              # actual implementation package
    ├── main.py
    ├── trainer_cli.py
    ├── web_app/app.py
    ├── modules/
    └── ...
```

## Quick Start

```bash
pip install -r requirements.txt
python main.py --process_folder images/
python web_app/app.py
python trainer_cli.py --train
```

If no images are present, CLI logs:

```text
No images found in images (supported: .png, .jpg, .jpeg)
```

## Self-learning Loop

1. `/predict` logs probability and metadata.
2. `trainer_cli.py --auto_label` fetches future market data and auto-labels pending predictions.
3. `trainer_cli.py --retrain_if_needed --retrain_threshold 200` retrains when enough data accumulates.

