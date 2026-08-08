from flask import Flask, render_template, request, jsonify
import os
import cv2
import pytesseract
from googletrans import Translator
import numpy as np
from transformers import pipeline, AutoModelForSequenceClassification, AutoTokenizer

app = Flask(__name__)

# Configure Tesseract
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
os.environ['TESSDATA_PREFIX'] = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tessdata')

# Initialize translator
translator = Translator()

# Initialize language detection
try:
    lang_detection = pipeline("text-classification", 
                            model="papluca/xlm-roberta-base-language-detection")
    LANG_MAP = {
        'en': 'English',
        'ta': 'Tamil',
        'hi': 'Hindi',
        'te': 'Telugu',
        'kn': 'Kannada',
        'ml': 'Malayalam'
    }
except Exception as e:
    print(f"Warning: Using simple language detection: {e}")
    lang_detection = None
    LANG_MAP = {}

def preprocess_image(image_path):
    try:
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError("Could not read image")
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))
        return cv2.dilate(thresh, kernel, iterations=1)
    except Exception as e:
        print(f"Image processing error: {e}")
        return None

def detect_language(text):
    if not text.strip() or not lang_detection:
        return "English"
    try:
        result = lang_detection(text[:512])
        return LANG_MAP.get(result[0]['label'], 'English')
    except:
        return "English"

def extract_text(image_path):
    try:
        processed_img = preprocess_image(image_path)
        if processed_img is None:
            return "", "Error"
            
        text = pytesseract.image_to_string(processed_img, lang='eng')
        
        if not text.strip():
            text = pytesseract.image_to_string(processed_img, config='--psm 6 --oem 3')
        
        lang = detect_language(text) if text.strip() else "Unknown"
        return text.strip(), lang
        
    except Exception as e:
        return f"Error: {str(e)}", "Error"

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/process', methods=['POST'])
def process():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    try:
        temp_path = "temp_upload.png"
        file.save(temp_path)
        
        extracted_text, detected_lang = extract_text(temp_path)
        
        translated_text = extracted_text
        if detected_lang != 'English' and extracted_text and not extracted_text.startswith('Error'):
            try:
                translated = translator.translate(extracted_text, dest='en')
                translated_text = translated.text
            except:
                translated_text = "Translation failed"
        
        if os.path.exists(temp_path):
            os.remove(temp_path)
        
        return jsonify({
            'extracted': extracted_text,
            'translated': translated_text,
            'language': detected_lang
        })
        
    except Exception as e:
        if 'temp_path' in locals() and os.path.exists(temp_path):
            os.remove(temp_path)
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    os.makedirs('tessdata', exist_ok=True)
    app.run(host='0.0.0.0', port=5007, debug=True)
