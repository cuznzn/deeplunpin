# Chart OCR Dataset Pipeline

차트(캔들) 이미지 → OCR 시간/메타 추출 → OHLCV 조회(Binance/Bybit/Yahoo) → 1h/3h/6h 미래 가격 라벨 → 데이터셋 누적 → 웹 업로드/즉시 예측 + 자가학습 파이프라인.

**경고: 이 시스템은 학습·연구 목적입니다. 실제 거래에 사용하지 마세요. 금융 손실에 대한 책임을 지지 않습니다.**

## 설치

### Tesseract OCR

- **Windows**: [Tesseract 설치](https://github.com/UB-Mannheim/tesseract/wiki) 후 PATH 추가  
  또는 `.env`에 `TESSERACT_CMD=C:/Program Files/Tesseract-OCR/tesseract.exe`
- **macOS**: `brew install tesseract`
- **Linux**: `apt install tesseract-ocr`

### Python 의존성

```bash
cd project
pip install -r requirements.txt
```

### 환경 변수

```bash
cp .env.example .env
# .env 편집: TESSERACT_CMD, MARKET_PROVIDER, DEFAULT_SYMBOL 등
```

### 설정 (선택)

```bash
cp config.example.yaml config.yaml
# config.yaml에서 라벨 임계치, 재학습 임계치 등 수정
```

## 실행

### 배치 처리 (images 폴더 일괄)

```bash
python main.py --process_folder images/
python main.py --process_folder images/ --symbol ETHUSDT --save_crops
```

### 웹 앱 (업로드 + 예측)

```bash
python web_app/app.py
# http://localhost:5000
```

### 학습 (수동)

```bash
python trainer_cli.py --train
```

재학습 트리거: `config.retrain_threshold`(기본 200)개 레코드 누적 시, 또는 주기적 스케줄로 `trainer.train()` 호출.

## 프로젝트 구조

```
project/
├── main.py           # CLI
├── config.py         # 설정 로드
├── modules/
│   ├── image_processor.py
│   ├── ocr_extractor.py
│   ├── market_api.py
│   ├── market_providers/   # binance, bybit, yahoo
│   ├── label_generator.py
│   ├── dataset_builder.py
│   └── trainer.py
├── web_app/
│   └── app.py
└── tests/
```

## API 엔드포인트

| Method | Path | 설명 |
|--------|------|------|
| GET | / | 업로드/예측 폼 |
| POST | /upload | 이미지 업로드, 백그라운드 라벨링 예약 |
| POST | /predict | 이미지 → 모델 확률 |
| GET | /status/\<id\> | 업로드 처리 상태 |

## 시장 데이터

- **Binance**: 기본, `api.binance.com`
- **Bybit**: `config.market_provider=bybit`
- **Yahoo Finance**: `config.market_provider=yahoo`, `yfinance` 사용

## 테스트

```bash
pytest tests/ -v
```

## Docker

```bash
docker build -t chart-ocr .
docker run -p 5000:5000 -v $(pwd)/datasets:/app/datasets -v $(pwd)/uploads:/app/uploads chart-ocr
```


## Self-learning loop

- `/predict` now stores prediction metadata in `datasets/predictions_pending.json`.
- A background scheduler checks pending predictions every 15 minutes, fetches future market data, generates labels, and appends records to `datasets/dataset.json`.
- When retrain threshold is reached, retraining can be triggered via `python trainer_cli.py --auto_retrain`.

### Maintenance commands

```bash
python trainer_cli.py --reconcile
python trainer_cli.py --auto_retrain
```
