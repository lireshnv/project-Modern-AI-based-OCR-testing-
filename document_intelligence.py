"""
Document Intelligence System with OCR and Translation
"""

import os
import re
import cv2
import numpy as np
import pytesseract
try:
    import easyocr
except Exception:  # pragma: no cover
    easyocr = None
from typing import Dict, Any, Optional, Tuple, List
import logging
from dataclasses import dataclass

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class DocumentResult:
    """Container for document processing results"""
    original_text: str
    translated_text: str
    confidence: float
    language: str
    document_type: str
    entities: Dict[str, Any]
    processed_image: Optional[np.ndarray] = None

class DocumentIntelligenceSystem:
    """
    Advanced Document Intelligence System with OCR and Translation
    """
    
    def __init__(self):
        # UI/API language codes (match the HTML dropdown values)
        self.supported_languages = {
            'tam': 'Tamil',
            'eng': 'English',
            'hin': 'Hindi',
            'tel': 'Telugu',
            'kan': 'Kannada',
            'mal': 'Malayalam',
        }

        # EasyOCR uses ISO-639-ish codes, not Tesseract codes.
        # NOTE: EasyOCR 1.7.2 in this environment does NOT support 'ml' (Malayalam).
        # Malayalam remains supported via Tesseract traineddata (mal.traineddata).
        self._easyocr_langs = ['en', 'ta', 'hi', 'te', 'kn']

        # Tesseract language codes (traineddata names)
        self._tesseract_lang_map = {
            'tam': 'tam',
            'eng': 'eng',
            'hin': 'hin',
            'tel': 'tel',
            'kan': 'kan',
            'mal': 'mal',
        }

        # Initialize OCR readers for each language
        self.ocr_readers = {}
        self._initialize_ocr()

        # Optional: explicitly configure Tesseract executable via env var
        tesseract_cmd = os.getenv("TESSERACT_CMD") or os.getenv("TESSERACT_EXE")
        if tesseract_cmd and os.path.exists(tesseract_cmd):
            pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
        else:
            # Best-effort Windows auto-detect (keeps runtime offline)
            common_paths = [
                r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
            ]
            for p in common_paths:
                if os.path.exists(p):
                    pytesseract.pytesseract.tesseract_cmd = p
                    break

        logger.info("Using pytesseract.tesseract_cmd=%s", getattr(pytesseract.pytesseract, 'tesseract_cmd', None))

        # Prefer repo-local tessdata to guarantee offline & consistent language availability.
        # This repo already contains tessdata/*.traineddata (including tam.traineddata).
        self._tessdata_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tessdata')
        if os.path.isdir(self._tessdata_dir):
            # Tesseract on Windows is picky: TESSDATA_PREFIX should typically end with a separator.
            os.environ.setdefault('TESSDATA_PREFIX', self._tessdata_dir + os.sep)
            logger.info("Using TESSDATA_PREFIX=%s", os.environ.get('TESSDATA_PREFIX'))

        self._tesseract_ready = True
        self._tesseract_error = None
        try:
            _ = pytesseract.get_tesseract_version()
        except Exception as e:
            self._tesseract_ready = False
            self._tesseract_error = str(e)

        # Detect installed Tesseract language packs once (offline).
        # This prevents failures/empty output when requesting languages that aren't installed.
        self._available_tesseract_langs = None
        try:
            if os.path.isdir(self._tessdata_dir):
                self._available_tesseract_langs = {
                    os.path.splitext(fn)[0]
                    for fn in os.listdir(self._tessdata_dir)
                    if fn.lower().endswith('.traineddata')
                }
            else:
                self._available_tesseract_langs = set(pytesseract.get_languages(config=""))
        except Exception as e:
            logger.warning("Could not determine available Tesseract languages: %s", str(e))

        # Lazy translation (only if local model exists)
        self._translators = {}

    def _initialize_ocr(self):
        """Initialize OCR engines for all supported languages"""
        try:
            if easyocr is None:
                logger.warning("EasyOCR is not installed; falling back to Tesseract-only OCR.")
                return

            model_dir = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                'pretrained_models',
                'easyocr',
            )
            os.makedirs(model_dir, exist_ok=True)

            # Offline guarantee: default is download disabled.
            # For one-time model fetch (training/setup phase), run with:
            #   EASYOCR_DOWNLOAD=1
            download_enabled = os.getenv('EASYOCR_DOWNLOAD', '0') == '1'

            # Initialize EasyOCR with all supported languages
            self.ocr_readers['easyocr'] = easyocr.Reader(
                self._easyocr_langs,
                gpu=False,  # Set to True if GPU is available
                model_storage_directory=model_dir,
                user_network_directory=model_dir,
                download_enabled=download_enabled,
                verbose=False,
            )
            logger.info(
                "Initialized EasyOCR with languages: %s",
                ", ".join(self.supported_languages.values()),
            )
        except Exception as e:
            logger.warning("EasyOCR unavailable; falling back to Tesseract-only OCR: %s", str(e))
            self.ocr_readers.pop('easyocr', None)
            return
    
    def _to_gray(self, image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image.copy()

    def _resize_for_ocr(self, image: np.ndarray) -> np.ndarray:
        """Upscale small images to improve OCR."""
        h, w = image.shape[:2]
        min_dim = min(h, w)
        if min_dim >= 1200:
            return image
        scale = 1200 / float(min_dim)
        new_w = int(round(w * scale))
        new_h = int(round(h * scale))
        return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

    def _generate_preprocess_variants(self, image: np.ndarray) -> List[np.ndarray]:
        """Generate multiple preprocessing variants and let OCR/ensemble pick the best."""
        variants: List[np.ndarray] = []

        # Start with RGB (Tesseract often performs better on true RGB than OpenCV BGR)
        if len(image.shape) == 3 and image.shape[2] == 3:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            rgb = self._resize_for_ocr(rgb)
            variants.append(rgb)

        gray = self._to_gray(image)
        gray = self._resize_for_ocr(gray)

        variants.append(gray)

        # Denoise + contrast normalize
        den = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(den)
        variants.append(clahe)

        # Otsu threshold
        _, otsu = cv2.threshold(clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        variants.append(otsu)

        # Inverted Otsu (useful for white-on-dark / low contrast receipts)
        _, otsu_inv = cv2.threshold(clahe, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        variants.append(otsu_inv)

        # Adaptive threshold
        adap = cv2.adaptiveThreshold(
            clahe, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 35, 11
        )
        variants.append(adap)

        # Slight sharpening
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
        sharp = cv2.filter2D(clahe, -1, kernel)
        variants.append(sharp)

        # Morph close to connect broken strokes
        k = np.ones((2, 2), np.uint8)
        morph = cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, k)
        variants.append(morph)

        # Remove duplicates by hashing bytes (cheap)
        uniq = []
        seen = set()
        for v in variants:
            key = (v.shape, int(v.mean()), int(v.std()))
            if key in seen:
                continue
            seen.add(key)
            uniq.append(v)
        return uniq

    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Default preprocessing (used for UI preview)."""
        # Deskew image first to improve OCR accuracy on rotated scans
        try:
            image = self._deskew(image)
        except Exception:
            pass

        variants = self._generate_preprocess_variants(image)
        return variants[2] if len(variants) > 2 else variants[0]

    def _deskew(self, image: np.ndarray) -> np.ndarray:
        """Estimate skew angle and rotate image to deskew scanned documents.

        This improves OCR accuracy on rotated or tilted scans.
        """
        try:
            gray = self._to_gray(image)
            # Invert so text becomes white on black for findNonZero
            thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
            coords = cv2.findNonZero(thresh)
            if coords is None or len(coords) < 10:
                return image
            rect = cv2.minAreaRect(coords)
            angle = rect[-1]
            if angle < -45:
                angle = -(90 + angle)
            else:
                angle = -angle

            (h, w) = image.shape[:2]
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            rotated = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            return rotated
        except Exception:
            return image

    def process_document_image(self, image: np.ndarray, language_hint: Optional[str] = None) -> DocumentResult:
        """Process a document from an in-memory image (no file I/O)."""
        try:
            # Use the same pipeline as process_document but starting from image
            text, confidence = self.extract_text(image, language_hint=language_hint)
            lang, lang_confidence = self.detect_language(text)

            translated_text = text
            script_to_lang = [
                (r'[\u0B80-\u0BFF]', 'tam'),
                (r'[\u0900-\u097F]', 'hin'),
                (r'[\u0C00-\u0C7F]', 'tel'),
                (r'[\u0C80-\u0CFF]', 'kan'),
                (r'[\u0D00-\u0D7F]', 'mal'),
            ]

            matched = False
            for pattern, sl in script_to_lang:
                if re.search(pattern, text):
                    translated_text = self.translate_text(translated_text, sl)
                    matched = True

            if (not matched) and (lang != 'eng'):
                translated_text = self.translate_text(text, lang)

            entities = self.extract_entities(translated_text, lang)
            doc_type = self._detect_document_type(translated_text, entities)

            return DocumentResult(
                original_text=text,
                translated_text=translated_text,
                confidence=confidence * (lang_confidence / 100),
                language=lang,
                document_type=doc_type,
                entities=entities,
                processed_image=self.preprocess_image(image)
            )
        except Exception as e:
            logger.exception("Error processing in-memory document: %s", str(e))
            raise

    def _tesseract_langs(self, language_hint: Optional[str]) -> str:
        # Internal override to force multilingual
        if language_hint == '__all__':
            requested = list(self._tesseract_lang_map.values())

        # Explicit language hint from UI
        elif language_hint and language_hint in self._tesseract_lang_map:
            requested = [self._tesseract_lang_map[language_hint]]
            # Documents often contain English digits/fields even when the main language is regional.
            if language_hint != 'eng':
                requested.append(self._tesseract_lang_map['eng'])

        # Auto: optimize for the main requirement Tamil+English first
        else:
            requested = [self._tesseract_lang_map['tam'], self._tesseract_lang_map['eng']]

        if self._available_tesseract_langs:
            available = [l for l in requested if l in self._available_tesseract_langs]
            # Always keep English if present
            if 'eng' in self._available_tesseract_langs and 'eng' not in available:
                available.append('eng')
            return '+'.join(available) if available else 'eng'

        return '+'.join(requested)

    def _tesseract_ocr(self, image: np.ndarray, language_hint: Optional[str]) -> Tuple[str, float]:
        if not self._tesseract_ready:
            return "", 0.0
        langs = self._tesseract_langs(language_hint)

        # Try multiple PSMs and pick the best. PSM 6 is good for blocks,
        # PSM 4/11/3 help with receipts, mixed layouts, sparse text.
        psm_candidates = [6, 4, 11, 3]
        best_text = ""
        best_conf = 0.0

        for psm in psm_candidates:
            extra = ''
            if os.path.isdir(getattr(self, '_tessdata_dir', '')):
                # Do NOT wrap in quotes; tesseract treats quotes as part of the path on Windows.
                extra = f' --tessdata-dir {self._tessdata_dir}'
            config = f'--oem 3 --psm {psm} -c preserve_interword_spaces=1{extra}'
            try:
                data = pytesseract.image_to_data(
                    image,
                    lang=langs,
                    config=config,
                    output_type=pytesseract.Output.DICT,
                )
                words = []
                confs = []
                for t, c in zip(data.get('text', []), data.get('conf', [])):
                    t = (t or '').strip()
                    try:
                        ci = float(c)
                    except Exception:
                        ci = -1.0
                    if t and ci >= 0:
                        words.append(t)
                        confs.append(ci)
                text = ' '.join(words).strip()
                conf = (float(np.mean(confs)) / 100.0) if confs else 0.0

                # Fallback: plain string
                if not text:
                    text = (pytesseract.image_to_string(image, lang=langs, config=config) or '').strip()

                # Score: confidence + amount of extracted characters
                score = (conf * 1.8) + min(1.0, len(text) / 250.0)
                best_score = (best_conf * 1.8) + min(1.0, len(best_text) / 250.0)
                if text and score > best_score:
                    best_text = text
                    best_conf = conf
            except Exception as e:
                logger.warning("Tesseract OCR failed (psm=%s, langs=%s): %s", psm, langs, str(e))

        return best_text, max(0.0, min(1.0, best_conf))

    def extract_text_fast(self, image: np.ndarray, language_hint: Optional[str] = None) -> Tuple[str, float]:
        """Faster, lower-latency extraction: limited preprocessing and PSM.

        Use this for quick interactive responses where latency matters.
        """
        if not self._tesseract_ready:
            return "", 0.0

        # Minimal preprocessing: grayscale + resize
        img = self._to_gray(image)
        img = self._resize_for_ocr(img)

        langs = self._tesseract_langs(language_hint)
        try:
            config = '--oem 3 --psm 6 -c preserve_interword_spaces=1'
            text = (pytesseract.image_to_string(img, lang=langs, config=config) or '').strip()
            # quick confidence estimate using image_to_data if available
            try:
                data = pytesseract.image_to_data(img, lang=langs, config=config, output_type=pytesseract.Output.DICT)
                confs = [float(c) for c in data.get('conf', []) if c not in (None, '')]
                conf = (float(np.mean(confs)) / 100.0) if confs else 0.0
            except Exception:
                conf = 0.0
            return text, max(0.0, min(1.0, conf))
        except Exception:
            return "", 0.0

    def _easyocr_ocr(self, image: np.ndarray) -> Tuple[str, float]:
        if 'easyocr' not in self.ocr_readers:
            return "", 0.0
        try:
            items = self.ocr_readers['easyocr'].readtext(image, detail=1, paragraph=True)
            texts = []
            confs = []
            for item in items:
                # item: (bbox, text, conf)
                if len(item) >= 3:
                    t = (item[1] or '').strip()
                    c = float(item[2])
                    if t:
                        texts.append(t)
                        confs.append(c)
            text = '\n'.join(texts).strip()
            conf = float(np.mean(confs)) if confs else 0.0
            return text, max(0.0, min(1.0, conf))
        except Exception as e:
            logger.warning("EasyOCR failed: %s", str(e))
            return "", 0.0
    
    def detect_language(self, text: str) -> Tuple[str, float]:
        """Detect the most probable language in the text"""
        # Simple character-based language detection
        char_counts = {lang: 0 for lang in self.supported_languages}
        total_chars = 0
        
        # Count character ranges for each language
        for char in text:
            # Tamil (0B80–0BFF)
            if '\u0B80' <= char <= '\u0BFF':
                char_counts['tam'] += 1
                total_chars += 1
            # Devanagari (Hindi) (0900–097F)
            elif '\u0900' <= char <= '\u097F':
                char_counts['hin'] += 1
                total_chars += 1
            # Telugu (0C00–0C7F)
            elif '\u0C00' <= char <= '\u0C7F':
                char_counts['tel'] += 1
                total_chars += 1
            # Kannada (0C80–0CFF)
            elif '\u0C80' <= char <= '\u0CFF':
                char_counts['kan'] += 1
                total_chars += 1
            # Malayalam (0D00–0D7F)
            elif '\u0D00' <= char <= '\u0D7F':
                char_counts['mal'] += 1
                total_chars += 1
            # Basic Latin (English)
            elif 'a' <= char.lower() <= 'z':
                char_counts['eng'] += 1
                total_chars += 1
        
        if total_chars == 0:
            return 'eng', 0.0
            
        # Calculate confidence as percentage of detected characters
        detected_lang = max(char_counts.items(), key=lambda x: x[1])
        confidence = (detected_lang[1] / total_chars) * 100
        
        return detected_lang[0], confidence
    
    def extract_text(self, image: np.ndarray, language_hint: Optional[str] = None) -> Tuple[str, float]:
        """Extract text using multiple preprocess variants + OCR engines and pick best."""
        if (not self._tesseract_ready) and ('easyocr' not in self.ocr_readers):
            raise RuntimeError(
                "No OCR backend is available. "
                "Fix by installing EasyOCR (pip install easyocr) OR installing Tesseract and setting TESSERACT_EXE to the full path of tesseract.exe. "
                f"Tesseract error: {self._tesseract_error}. "
                f"Current pytesseract.tesseract_cmd={getattr(pytesseract.pytesseract, 'tesseract_cmd', None)}"
            )

        variants = self._generate_preprocess_variants(image)

        best_text = ""
        best_score = -1.0
        best_conf = 0.0

        hints_to_try = [language_hint]
        if language_hint is None:
            # Fallback multilingual pass if Tamil+English doesn't pick up content
            hints_to_try.append('__all__')

        # Score combines confidence + content length
        def score(text: str, conf: float) -> float:
            t = (text or '').strip()
            if not t:
                return -1.0
            return (conf * 1.8) + min(1.0, len(t) / 250.0)

        for hint in hints_to_try:
            for v in variants:
                t_text, t_conf = self._tesseract_ocr(v, hint)
                e_text, e_conf = self._easyocr_ocr(v)

                t_score = score(t_text, t_conf)
                e_score = score(e_text, e_conf)

                if t_score > best_score:
                    best_text, best_score, best_conf = t_text, t_score, t_conf
                if e_score > best_score:
                    best_text, best_score, best_conf = e_text, e_score, e_conf

        return (best_text or '').strip(), max(0.0, min(1.0, best_conf))
    
    def translate_text(self, text: str, source_lang: str) -> str:
        """Translate text to English.

        Offline guarantee:
        - We ONLY translate if a local model directory is present.
        - We always set local_files_only=True so transformers cannot download.
        """
        if not (text or '').strip():
            return ""
        if source_lang in ('eng', 'en'):
            return text

        translation_specs = {
            'tam': {
                'env': 'TA_EN_MODEL_DIR',
                'dir': 'opus-mt-ta-en',
                'pattern': r'[\u0B80-\u0BFF]+',
            },
            'hin': {
                'env': 'HI_EN_MODEL_DIR',
                'dir': 'opus-mt-hi-en',
                'pattern': r'[\u0900-\u097F]+',
            },
            'tel': {
                'env': 'TE_EN_MODEL_DIR',
                'dir': 'opus-mt-te-en',
                'pattern': r'[\u0C00-\u0C7F]+',
            },
            'kan': {
                'env': 'KN_EN_MODEL_DIR',
                'dir': 'opus-mt-kn-en',
                'pattern': r'[\u0C80-\u0CFF]+',
            },
            'mal': {
                'env': 'ML_EN_MODEL_DIR',
                'dir': 'opus-mt-ml-en',
                'pattern': r'[\u0D00-\u0D7F]+',
            },
        }

        spec = translation_specs.get(source_lang)
        if not spec:
            return text

        model_dir = os.getenv(
            spec['env'],
            os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pretrained_models', spec['dir']),
        )

        if not os.path.isdir(model_dir):
            return text

        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        except Exception:
            return text

        try:
            if source_lang not in self._translators:
                tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
                model = AutoModelForSeq2SeqLM.from_pretrained(model_dir, local_files_only=True)
                device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                model = model.to(device)
                model.eval()
                self._translators[source_lang] = (tokenizer, model, device)

            tokenizer, model, device = self._translators[source_lang]

            def translate_chunk(chunk: str) -> str:
                c = (chunk or '').strip()
                if not c:
                    return chunk
                inputs = tokenizer(c, return_tensors='pt', truncation=True, max_length=256).to(device)
                with torch.no_grad():
                    out = model.generate(**inputs, max_length=256)
                return tokenizer.batch_decode(out, skip_special_tokens=True)[0]

            pattern = spec['pattern']

            if re.search(r'[A-Za-z]', text) and re.search(pattern, text):
                def repl(m: re.Match) -> str:
                    seg = m.group(0)
                    try:
                        tr = translate_chunk(seg)
                        return tr if (tr or '').strip() else seg
                    except Exception:
                        return seg

                return re.sub(pattern, repl, text)

            return translate_chunk(text)
        except Exception:
            return text

        return text
    
    def extract_entities(self, text: str, lang: str) -> Dict[str, Any]:
        """Extract entities like amounts, dates, etc. from text"""
        # Placeholder implementation
        return {
            'amounts': [],
            'dates': [],
            'names': []
        }
    
    def process_document(self, image_path: str, language_hint: Optional[str] = None) -> DocumentResult:
        """Process a document image and return structured results"""
        try:
            # Read image
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not read image: {image_path}")
            
            # Extract text
            text, confidence = self.extract_text(image, language_hint=language_hint)
            
            # Detect language
            lang, lang_confidence = self.detect_language(text)
            
            # Translate to English if not already
            translated_text = text

            script_to_lang = [
                (r'[\u0B80-\u0BFF]', 'tam'),
                (r'[\u0900-\u097F]', 'hin'),
                (r'[\u0C00-\u0C7F]', 'tel'),
                (r'[\u0C80-\u0CFF]', 'kan'),
                (r'[\u0D00-\u0D7F]', 'mal'),
            ]

            matched = False
            for pattern, sl in script_to_lang:
                if re.search(pattern, text):
                    translated_text = self.translate_text(translated_text, sl)
                    matched = True

            if (not matched) and (lang != 'eng'):
                translated_text = self.translate_text(text, lang)
            
            # Extract entities
            entities = self.extract_entities(translated_text, lang)
            
            # Determine document type (simplified)
            doc_type = self._detect_document_type(translated_text, entities)
            
            return DocumentResult(
                original_text=text,
                translated_text=translated_text,
                confidence=confidence * (lang_confidence / 100),
                language=lang,
                document_type=doc_type,
                entities=entities,
                processed_image=self.preprocess_image(image)
            )
            
        except Exception as e:
            logger.error("Error processing document: %s", str(e))
            raise
    
    def _detect_document_type(self, text: str, entities: Dict[str, Any]) -> str:
        """Detect the type of document based on text content"""
        text_lower = text.lower()
        
        if any(term in text_lower for term in ['cheque', 'check', 'bank']):
            return 'cheque'
        elif any(term in text_lower for term in ['invoice', 'bill']):
            return 'invoice'
        elif any(term in text_lower for term in ['receipt']):
            return 'receipt'
        elif any(term in text_lower for term in ['form', 'application']):
            return 'form'
        else:
            return 'unknown'

# Singleton instance
DOCUMENT_INTELLIGENCE = DocumentIntelligenceSystem()

def get_document_intelligence() -> DocumentIntelligenceSystem:
    """Get the global document intelligence instance"""
    return DOCUMENT_INTELLIGENCE
