# deeplunpin

Self-improving chart-image AI pipeline.

## Quick start (from repository root)

```bash
pip install -r requirements.txt
python main.py --process_folder images/
python web_app/app.py
python trainer_cli.py --train
```

## Expected structure

```text
deeplunpin/
├── main.py                  # root wrapper -> deepluning/main.py
├── trainer_cli.py           # root wrapper -> deepluning/trainer_cli.py
├── requirements.txt         # includes deepluning/requirements.txt
├── web_app/
│   └── app.py               # root wrapper -> deepluning/web_app/app.py
├── images/                  # place chart images here (png/jpg/jpeg)
├── deepluning/
│   ├── main.py
│   ├── trainer_cli.py
│   ├── config.py
│   ├── modules/
│   │   ├── image_processor.py
│   │   ├── ocr_extractor.py
│   │   ├── market_api.py
│   │   ├── label_generator.py
│   │   ├── dataset_builder.py
│   │   ├── trainer.py
│   │   └── self_learning.py
│   ├── web_app/
│   │   ├── app.py
│   │   └── templates/upload.html
│   ├── datasets/            # auto-generated
│   ├── uploads/             # auto-generated
│   └── models/              # auto-generated checkpoints
└── ...
```

## Notes
- `main.py` now resolves `images/` from multiple base paths and scans recursively.
- `/predict` now returns explicit `UP`/`DOWN` probabilities and logs pending predictions.
- Background self-learning job resolves due predictions, auto-labels them, appends dataset rows, and triggers retraining after threshold.
