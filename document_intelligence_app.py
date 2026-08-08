"""
Document Intelligence Web Application
"""

import os
import tempfile
from pathlib import Path
import sys
import time
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
import cv2
import numpy as np

from document_intelligence import get_document_intelligence
import hashlib
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import uuid
import tempfile
from typing import Dict

# Initialize Flask app
app = Flask(__name__)
app.config.update(
    UPLOAD_FOLDER=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'uploads'),
    MAX_CONTENT_LENGTH=16 * 1024 * 1024,  # 16MB max upload
    ALLOWED_EXTENSIONS={'png', 'jpg', 'jpeg', 'pdf'}
)

STATIC_VERSION = str(int(time.time()))

# Ensure upload directory exists
Path(app.config['UPLOAD_FOLDER']).mkdir(exist_ok=True)

doc_intel = get_document_intelligence()

# Simple thread pool for concurrent processing
EXECUTOR = ThreadPoolExecutor(max_workers=(os.cpu_count() or 2))

# Simple in-memory LRU cache for recent OCR results (key: sha256 of bytes)
class SimpleLRUCache:
    def __init__(self, max_items=128):
        self.lock = threading.Lock()
        self.max_items = max_items
        self.data = OrderedDict()

    def get(self, key):
        with self.lock:
            v = self.data.get(key)
            if v is not None:
                # move to end (most recently used)
                self.data.move_to_end(key)
            return v

    def set(self, key, value):
        with self.lock:
            self.data[key] = value
            self.data.move_to_end(key)
            if len(self.data) > self.max_items:
                self.data.popitem(last=False)

CACHE = SimpleLRUCache(max_items=256)

# Job tracking for async processing
JOBS: Dict[str, Dict] = {}
JOBS_LOCK = threading.Lock()

def allowed_file(filename):
    """Check if the file has an allowed extension."""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

@app.route('/')
def index():
    """Render the main page."""
    return render_template('document_intelligence.html', static_version=STATIC_VERSION)

@app.after_request
def add_no_cache_headers(response):
    response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '0'
    return response

@app.route('/process', methods=['POST'])
def process_document():
    """Process uploaded document and return results."""
    # Check if a file was uploaded
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']
    
    # Check if file is selected
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    # Check file extension
    if not file or not allowed_file(file.filename):
        return jsonify({
            'error': 'Invalid file type. Allowed types: ' + 
                    ', '.join(app.config['ALLOWED_EXTENSIONS'])
        }), 400
    
    temp_path = None
    rendered_path = None

    try:
        filename = secure_filename(file.filename)
        language_hint = request.form.get('language')
        if language_hint == 'auto':
            language_hint = None

        ext = filename.rsplit('.', 1)[1].lower()

        # For images, avoid disk I/O: process in-memory
        if ext != 'pdf':
            data = file.read()
            # Compute cache key
            key = hashlib.sha256(data).hexdigest()
            cached = CACHE.get(key)
            if cached:
                result = cached
            else:
                arr = np.frombuffer(data, dtype=np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if img is None:
                    # Fallback to saving file if decode fails
                    temp_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                    file.stream.seek(0)
                    file.save(temp_path)
                    result = doc_intel.process_document(temp_path, language_hint=language_hint)
                else:
                    # Fast mode option
                    fast_mode = request.form.get('fast', '0') == '1'
                    if fast_mode and hasattr(doc_intel, 'extract_text_fast'):
                        # use faster extraction path (run direct, it's lightweight)
                        result = doc_intel.process_document_image(img, language_hint=language_hint)
                    else:
                        # run processing in thread pool to allow concurrent requests
                        future = EXECUTOR.submit(doc_intel.process_document_image, img, language_hint)
                        result = future.result(timeout=120)
                # store in cache
                try:
                    CACHE.set(key, result)
                except Exception:
                    pass
        else:
            # PDF: save, render first page to image
            temp_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(temp_path)
            try:
                import fitz  # PyMuPDF
            except Exception as e:
                return jsonify({
                    'error': 'PDF uploaded but PDF rendering backend is missing. Install PyMuPDF or upload an image. ' + str(e)
                }), 400

            doc = fitz.open(temp_path)
            if doc.page_count < 1:
                return jsonify({'error': 'PDF has no pages'}), 400

            page = doc.load_page(0)
            pix = page.get_pixmap(dpi=300)
            rendered_path = os.path.join(app.config['UPLOAD_FOLDER'], f"rendered_{Path(filename).stem}.png")
            pix.save(rendered_path)
            result = doc_intel.process_document(rendered_path, language_hint=language_hint)

        processed_filename = None
        if result.processed_image is not None:
            processed_filename = f"processed_{Path(filename).stem}.png"
            processed_path = os.path.join(app.config['UPLOAD_FOLDER'], processed_filename)
            cv2.imwrite(processed_path, result.processed_image)

        response = {
            'success': True,
            'original_text': result.original_text,
            'translated_text': result.translated_text,
            'confidence': result.confidence,
            'language': result.language,
            'document_type': result.document_type,
            'entities': result.entities,
            'original_image': filename,
            'processed_image': processed_filename,
        }

        if not (result.original_text or '').strip():
            response['warning'] = 'OCR returned empty text. Try a higher-resolution image, better lighting, or a tighter crop.'

        return jsonify(response)

    except Exception as e:
        app.logger.exception("Error processing document")
        return jsonify({'error': str(e)}), 500

    finally:
        for p in [temp_path, rendered_path]:
            if p and os.path.exists(p):
                try:
                    os.remove(p)
                except Exception:
                    pass

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    """Serve uploaded files."""
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


def _process_bytes_worker(data: bytes, filename: str, language_hint: str, fast_mode: bool):
    """Worker helper to process raw uploaded bytes and return DocumentResult-like dict."""
    ext = filename.rsplit('.', 1)[1].lower()
    # Try decode image
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is not None:
        if fast_mode and hasattr(doc_intel, 'extract_text_fast'):
            res = doc_intel.process_document_image(img, language_hint=language_hint)
        else:
            res = doc_intel.process_document_image(img, language_hint=language_hint)
        return res

    # If it's not an image, write temp file and call process_document
    tf = tempfile.NamedTemporaryFile(delete=False, suffix='.' + ext, dir=app.config['UPLOAD_FOLDER'])
    try:
        tf.write(data)
        tf.flush()
        tf.close()
        res = doc_intel.process_document(tf.name, language_hint=language_hint)
        return res
    finally:
        try:
            os.remove(tf.name)
        except Exception:
            pass


@app.route('/submit', methods=['POST'])
def submit_document():
    """Submit a document for async processing. Returns a job id immediately."""
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type'}), 400

    data = file.read()
    language_hint = request.form.get('language')
    if language_hint == 'auto':
        language_hint = None
    fast_mode = request.form.get('fast', '0') == '1'

    job_id = uuid.uuid4().hex
    with JOBS_LOCK:
        JOBS[job_id] = {'status': 'pending', 'result': None, 'error': None, 'started_at': time.time()}

    def _run():
        try:
            res = _process_bytes_worker(data, secure_filename(file.filename), language_hint, fast_mode)
            with JOBS_LOCK:
                JOBS[job_id].update({'status': 'done', 'result': res, 'finished_at': time.time()})
        except Exception as e:
            with JOBS_LOCK:
                JOBS[job_id].update({'status': 'error', 'error': str(e), 'finished_at': time.time()})

    EXECUTOR.submit(_run)
    return jsonify({'job_id': job_id, 'status': 'pending'})


@app.route('/status/<job_id>')
def job_status(job_id):
    with JOBS_LOCK:
        j = JOBS.get(job_id)
        if not j:
            return jsonify({'error': 'Unknown job id'}), 404
        return jsonify({'job_id': job_id, 'status': j.get('status'), 'error': j.get('error')})


@app.route('/result/<job_id>')
def job_result(job_id):
    with JOBS_LOCK:
        j = JOBS.get(job_id)
        if not j:
            return jsonify({'error': 'Unknown job id'}), 404
        if j.get('status') != 'done':
            return jsonify({'status': j.get('status')}), 202
        res = j.get('result')
        if not res:
            return jsonify({'error': 'No result available'}), 500
        response = {
            'success': True,
            'original_text': res.original_text,
            'translated_text': res.translated_text,
            'confidence': res.confidence,
            'language': res.language,
            'document_type': res.document_type,
            'entities': res.entities,
        }
        return jsonify(response)


@app.route('/benchmark')
def benchmark():
    """Run a quick local benchmark over a few images in data/train and report average latency."""
    sample_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'train')
    if not os.path.isdir(sample_dir):
        return jsonify({'error': 'Sample data not found'}), 404
    files = [os.path.join(sample_dir, f) for f in os.listdir(sample_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))][:5]
    if not files:
        return jsonify({'error': 'No sample images found'}), 404
    results = []
    for p in files:
        try:
            img = cv2.imread(p)
            if img is None:
                continue
            t0 = time.time()
            _ = doc_intel.process_document_image(img)
            dt = time.time() - t0
            results.append(dt)
        except Exception as e:
            results.append(None)
    stats = {
        'count': len(results),
        'avg_seconds': float(sum([r for r in results if r is not None]) / max(1, len([r for r in results if r is not None]))),
        'samples': results,
    }
    return jsonify(stats)

if __name__ == '__main__':
    # Create necessary directories
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    
    # Run the app on port 5555 with debug mode on
    print("Starting Document Intelligence System...")
    print(f"Python executable: {sys.executable}")
    host = os.environ.get('HOST', '0.0.0.0')
    port = 5555
    if len(sys.argv) > 1:
        try:
            port = int(sys.argv[1])
        except Exception:
            port = 5555
    port = int(os.environ.get('PORT', port))
    print(f"Server will run at: http://localhost:{port}")
    app.run(host=host, port=port, debug=True)
