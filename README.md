# Multilingual Cheque Intelligence Model

A custom deep learning model for OCR error correction, translation, and entity extraction from Indian language cheques.

## Overview

This project implements a **multi-task learning architecture** that learns to:
1. **Correct OCR errors** from noisy regional language text
2. **Identify language** from OCR output
3. **Translate** regional languages to English
4. **Extract structured fields** (payee, amount, date, bank info)

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    INPUT LAYER                          │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐ │
│  │ OCR Tokens   │  │ BBox Coords  │  │ Image Feat.  │ │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘ │
│         │                  │                  │         │
└─────────┼──────────────────┼──────────────────┼─────────┘
          │                  │                  │
          └──────────────────┼──────────────────┘
                             │
          ┌──────────────────▼──────────────────┐
          │     TRANSFORMER ENCODER BACKBONE    │
          │   (IndicBERT / mBERT / Custom ViT)  │
          └──────────────────┬──────────────────┘
                             │
          ┌──────────────────┼──────────────────┐
          │                  │                  │
    ┌─────▼─────┐    ┌──────▼──────┐    ┌─────▼─────┐
    │ Language  │    │ OCR Correct │    │ Translate │
    │    ID     │    │    Head     │    │   Head    │
    └───────────┘    └─────────────┘    └───────────┘
                             │
                    ┌────────▼────────┐
                    │ Entity Extract  │
                    │     Head        │
                    └─────────────────┘
```

## Features

- ✅ **Offline Training & Inference** - No cloud dependencies
- ✅ **Multi-task Learning** - Single model, multiple objectives
- ✅ **5 Indian Languages** - Tamil, Hindi, Telugu, Kannada, Malayalam
- ✅ **OCR Noise Correction** - Learnable error correction
- ✅ **Cross-lingual Transfer** - Shared representations
- ✅ **Confidence Estimation** - Per-field confidence scores
- ✅ **Modular Design** - Research-grade, extensible code

## Project Structure

```
.
├── config.yaml                 # Configuration file
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── ARCHITECTURE.md             # Detailed architecture design
├── src/
│   ├── __init__.py
│   ├── model/
│   │   ├── __init__.py
│   │   ├── backbone.py         # Transformer backbone
│   │   ├── heads.py            # Task-specific heads
│   │   └── multitask_model.py  # Main model class
│   ├── data/
│   │   ├── __init__.py
│   │   ├── dataset.py          # Dataset class
│   │   ├── ocr_engine.py       # OCR extraction
│   │   ├── noise_modeling.py   # OCR noise simulation
│   │   └── augmentation.py     # Data augmentation
│   ├── training/
│   │   ├── __init__.py
│   │   ├── trainer.py          # Training loop
│   │   ├── losses.py           # Multi-task losses
│   │   └── metrics.py          # Evaluation metrics
│   └── inference/
│       ├── __init__.py
│       ├── pipeline.py         # Inference pipeline
│       └── postprocess.py      # Post-processing
├── scripts/
│   ├── train.py                # Training script
│   ├── evaluate.py             # Evaluation script
│   ├── infer.py                # Inference script
│   └── prepare_data.py         # Data preparation
└── data/
    ├── train/                  # Training data
    ├── val/                    # Validation data
    └── test/                   # Test data
```

## Installation

1. **Install dependencies:**
```bash
pip install -r requirements.txt
```

2. **Install Tesseract OCR (offline):**
- Windows: Download from [GitHub](https://github.com/UB-Mannheim/tesseract/wiki)
- Linux: `sudo apt-get install tesseract-ocr tesseract-ocr-tam tesseract-ocr-hin tesseract-ocr-tel tesseract-ocr-kan tesseract-ocr-mal`

3. **Download pretrained models (one-time, offline):**
```bash
python scripts/download_models.py
```

## Dataset Format

Each training sample is a JSON file:

```json
{
  "image_path": "cheque_001.jpg",
  "ocr_text": "ரூபாய் பத்தாயிரம் மட்டும்",
  "ocr_bboxes": [[x1, y1, x2, y2, text], ...],
  "ground_truth": {
    "language": "ta",
    "corrected_text": "ரூபாய் பத்தாயிரம் மட்டும்",
    "english_translation": "Rupees Ten Thousand Only",
    "entities": {
      "PAYEE": "John Doe",
      "AMOUNT_WORDS": "Ten Thousand Only",
      "AMOUNT_NUMERIC": "10000",
      "DATE": "15/03/2024",
      "BANK_NAME": "State Bank of India",
      "ACCOUNT_NUMBER": "1234567890",
      "IFSC": "SBIN0001234"
    }
  },
  "metadata": {
    "cheque_type": "standard",
    "image_quality": "high"
  }
}
```

## Training

```bash
python scripts/train.py --config config.yaml
```

Training supports:
- Resume from checkpoint
- Multi-GPU training
- Gradient accumulation
- TensorBoard logging

## Inference

```bash
python scripts/infer.py --image path/to/cheque.jpg --output results.json
```

## Model Architecture Details

See [ARCHITECTURE.md](ARCHITECTURE.md) for detailed design.

## License

Research use only.

