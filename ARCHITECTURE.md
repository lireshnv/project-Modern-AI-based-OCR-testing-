# Document Intelligence System Architecture

## Overview
This document outlines the architecture of the Document Intelligence System, which provides OCR and translation capabilities for multiple Indian languages.

## System Components

### 1. Frontend
- **Framework**: HTML5, CSS3, JavaScript
- **UI Libraries**: Custom CSS with responsive design
- **Key Features**:
  - Drag-and-drop file upload
  - Language selection dropdown
  - Dual-column results display (Original & Translated text)
  - Interactive copy buttons

### 2. Backend (Flask Server)
- **Framework**: Python Flask
- **Main Components**:
  - `document_intelligence.py`: Core application logic
  - `app.py`: Flask application entry point
  - `config.yaml`: Configuration management

### 3. OCR Engine
#### Dual-Engine Architecture:

1. **Primary: EasyOCR**
   - **Languages**: English, Tamil, Hindi, Telugu, Kannada
   - **Storage**: `pretrained_models/easyocr/`
   - **Configuration**:
     ```python
     easyocr.Reader(
         ['en', 'ta', 'hi', 'te', 'kn'],  # Supported languages
         gpu=False,  # CPU mode
         model_storage_directory='pretrained_models/easyocr'
     )
     ```

2. **Fallback: Tesseract OCR**
   - **Languages**: Tamil, English, Hindi, Telugu, Kannada, Malayalam
   - **Storage**: `tessdata/` directory
   - **Configuration**:
     - Auto-detects Tesseract installation
     - Uses `TESSDATA_PREFIX` environment variable
     - Supports multiple PSM (Page Segmentation Modes)

### 4. Translation System
- **Models**: Helsinki-NLP OPUS models
- **Supported Translations**:
  - Tamil → English
  - Hindi → English
  - Telugu → English
  - Kannada → English
  - Malayalam → English
- **Model Storage**: `pretrained_models/`

### 5. Data Flow
1. User uploads document/image
2. System processes image through OCR pipeline:
   ```
   Input Image → Preprocessing → OCR (EasyOCR → Tesseract) → Text Extraction
   ```
3. Extracted text is processed for language detection
4. If not English, text is translated using appropriate model
5. Results are displayed in dual-column format

### 6. Directory Structure
```
.
├── pretrained_models/      # Downloaded ML models
│   ├── easyocr/           # EasyOCR model files
│   └── opus-mt-*-en/      # Translation models
├── tessdata/              # Tesseract language data
├── templates/             # HTML templates
│   └── document_intelligence.html
├── scripts/               # Utility scripts
│   ├── download_models.py
│   └── train.py
├── document_intelligence.py  # Main application
├── requirements.txt       # Python dependencies
└── config.yaml           # Configuration file
```

### 7. Performance Considerations
- **OCR Optimization**:
  - Image preprocessing (denoising, thresholding)
  - Fallback mechanism between OCR engines
  - Caching of OCR results
- **Translation Optimization**:
  - On-demand model loading
  - Batch processing of text
  - Caching of translations

### 8. Error Handling
- Graceful degradation when models are not available
- Fallback mechanisms for failed operations
- User-friendly error messages

### 9. Dependencies
- **Core**: Python 3.8+
- **OCR**: easyocr, pytesseract, opencv-python
- **ML**: torch, transformers
- **Web**: Flask, Flask-CORS
- **Utilities**: numpy, Pillow, pyyaml

### 10. Extension Points
1. Add support for more languages
2. Implement GPU acceleration
3. Add document type classification
4. Integrate with cloud storage for document management
