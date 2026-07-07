import os
import sys
import io
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

app = Flask(__name__)
CORS(app)

cls_names = ['minor', 'severe', 'completely_damaged']
prd_map = {'car': 0, 'bottle': 1, 'box': 2, 'phone': 3, 'laptop': 4, 'chair': 5, 'table': 6, 'tv': 7, 'crate': 8, 'vase': 9}
sz = 224
mod = None
mod_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'model', 'damage_model.keras')

print('checking model at', mod_path, flush=True)

if not os.path.exists(mod_path):
    print('model not found', flush=True)
else:
    try:
        from tensorflow.keras.models import load_model
        from tensorflow.keras.preprocessing.image import load_img, img_to_array
        mod = load_model(mod_path)
        print('model loaded', flush=True)
    except Exception as e:
        print('model load failed:', str(e), flush=True)

@app.route('/')
def h():
    if mod is None:
        return jsonify({'status': 'no model', 'path': mod_path, 'exists': os.path.exists(mod_path)})
    return jsonify({'status': 'ok'})

@app.route('/predict', methods=['POST'])
def predict():
    global mod
    if mod is None:
        return jsonify({'error': 'model not loaded'}), 500
    if 'file' not in request.files:
        return jsonify({'error': 'no file'}), 400
    f = request.files['file']
    if f.filename == '':
        return jsonify({'error': 'empty file'}), 400
    prd_nm = request.form.get('product_name', '')
    prd_nm = prd_nm.strip().lower()
    if prd_nm not in prd_map:
        return jsonify({'error': 'unknown product: ' + prd_nm}), 400
    buf = io.BytesIO(f.read())
    img = load_img(buf, target_size=(sz, sz))
    x = img_to_array(img)
    x = np.expand_dims(x, axis=0) / 255.0
    pi = np.array([[prd_map[prd_nm]]])
    pred = mod.predict([x, pi])[0]
    idx = int(np.argmax(pred))
    label = cls_names[idx]
    conf = float(pred[idx])
    return jsonify({'damage': label, 'confidence': conf, 'product': prd_nm})

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
