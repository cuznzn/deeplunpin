# Recommended Project Structure

```text
project/
├── main.py                    # root compatibility CLI entrypoint
├── trainer_cli.py             # root compatibility trainer entrypoint
├── requirements.txt           # root dependency file
├── web_app/
│   └── app.py                 # root compatibility Flask entrypoint
├── deepluning/                # implementation package root
│   ├── main.py
│   ├── trainer_cli.py
│   ├── config.py
│   ├── requirements.txt
│   ├── modules/
│   │   ├── image_processor.py
│   │   ├── ocr_extractor.py
│   │   ├── market_api.py
│   │   ├── label_generator.py
│   │   ├── dataset_builder.py
│   │   ├── trainer.py
│   │   ├── self_learning.py
│   │   └── project_setup.py
│   └── web_app/
│       ├── app.py
│       └── templates/upload.html
├── images/                    # chart images input folder (auto-created)
├── uploads/                   # user-uploaded images (auto-created)
├── datasets/                  # dataset and prediction logs (auto-created)
├── models/                    # trained weights (auto-created)
└── logs/                      # pipeline logs (auto-created)
```

## Notes

- Running `python main.py --process_folder images/` from project root now works.
- Running `python web_app/app.py` from project root now works.
- Running `python trainer_cli.py --train` from project root now works.
- Missing runtime folders are auto-created.
