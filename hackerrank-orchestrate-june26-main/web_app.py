from flask import Flask, render_template, send_from_directory, request, redirect, url_for
import pandas as pd
import os
import time
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent / 'code'))

# Import pipeline entrypoints
from main import process_claim
from config import IMAGE_BASE_PATH, USER_HISTORY_CSV, EVIDENCE_CSV
from utils import setup_logging

app = Flask(__name__, template_folder='templates', static_folder='static')

OUTPUT_CSV = os.getenv('OUTPUT_CSV', 'output.csv')

# Load auxiliary data once
setup_logging()
if os.path.exists(USER_HISTORY_CSV):
    user_history_df = pd.read_csv(USER_HISTORY_CSV)
else:
    user_history_df = pd.DataFrame()

if os.path.exists(EVIDENCE_CSV):
    evidence_df = pd.read_csv(EVIDENCE_CSV)
else:
    evidence_df = pd.DataFrame()


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/results')
def results():
    if os.path.exists(OUTPUT_CSV):
        df = pd.read_csv(OUTPUT_CSV)
        records = df.to_dict(orient='records')
    else:
        records = []
    return render_template('results.html', records=records)


@app.route('/submit', methods=['GET', 'POST'])
def submit():
    if request.method == 'GET':
        return render_template('submit.html')

    # POST: process uploaded images and claim text
    claim_text = request.form.get('user_claim', '')
    claim_object = request.form.get('claim_object', 'package')
    user_id = f"web_user_{int(time.time())}"

    # Handle file uploads
    uploaded_files = request.files.getlist('images')
    saved_paths = []
    upload_folder = Path(IMAGE_BASE_PATH) / 'images' / 'uploaded' / user_id
    upload_folder.mkdir(parents=True, exist_ok=True)

    for f in uploaded_files:
        if f and f.filename:
            dest = upload_folder / f.filename
            f.save(dest)
            # store relative path expected by pipeline
            rel = str(Path('images') / 'uploaded' / user_id / f.filename)
            saved_paths.append(rel)

    image_paths_str = ";".join(saved_paths) if saved_paths else ""

    # Build a minimal row dict like the CSV
    row = {
        'user_id': user_id,
        'image_paths': image_paths_str,
        'user_claim': claim_text,
        'claim_object': claim_object
    }

    # Process claim
    result = process_claim(row, user_history_df, evidence_df)

    # Append to output CSV for visibility
    if os.path.exists(OUTPUT_CSV):
        out_df = pd.read_csv(OUTPUT_CSV)
        # pandas.DataFrame.append is removed in newer pandas; use concat
        out_df = pd.concat([out_df, pd.DataFrame([result])], ignore_index=True)
    else:
        out_df = pd.DataFrame([result])

    out_df.to_csv(OUTPUT_CSV, index=False)

    # Redirect to index with a success flag so UI can show a confirmation
    return redirect(url_for('index', status='success'))


@app.route('/static/<path:path>')
def static_proxy(path):
    return send_from_directory('static', path)


@app.route('/images/<path:filename>')
def dataset_image(filename):
    # Serve images from the dataset folder (IMAGE_BASE_PATH)
    # IMAGE_BASE_PATH is configured in config.py and typically points to 'dataset/'
    # The filename is the relative path inside the dataset folder (e.g. images/sample/case_001/img.jpg)
    return send_from_directory(IMAGE_BASE_PATH, filename)


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8080, debug=True)
