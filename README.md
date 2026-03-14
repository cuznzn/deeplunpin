# DeepLunpin - Self-learning chart AI pipeline

This repository contains a chart-image based AI workflow:

1. Upload/process chart image
2. OCR + metadata extraction
3. Direction probability prediction (UP/DOWN)
4. Prediction logging
5. Market API future-price check
6. Auto labeling
7. Periodic retraining trigger

## Recommended project structure

```text
project/
├── images/                # input images for batch CLI
├── dataset/               # optional user dataset folder
├── uploads/               # web uploads
├── model/                 # optional model export folder
├── web_app/
│   └── app.py             # root Flask entrypoint
├── main.py                # root batch entrypoint
├── trainer_cli.py         # root trainer entrypoint
├── requirements.txt       # root requirements forwarding
└── deepluning/
    ├── modules/
    ├── web_app/
    ├── main.py
    ├── trainer_cli.py
    └── requirements.txt
```

## Run

```bash
pip install -r requirements.txt
python main.py --process_folder images/
python web_app/app.py
python trainer_cli.py --train
```

## Notes

- If `images/` is empty, the CLI logs: `No images found...`.
- Web `/predict` now returns both fine-grained class probabilities and aggregated `UP`/`DOWN` percentages.
- Self-learning settlement endpoint: `POST /self_learning/settle`.
