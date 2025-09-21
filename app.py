# app.py
from flask import Flask
from flask_cors import CORS
from apis.classify_api import classify_api
from apis.train_api import train_api
from apis.remove_bg_api import remove_bg_api
from apis.sift_api import sift_api
from apis.similarity_api import similarity_api
import os

app = Flask(__name__)
CORS(app)

# Configs
app.config['TEMP_FOLDER'] = 'temp'
app.config['RESULT_FOLDER'] = 'results'
app.config['IMAGE_FOLDER'] = 'goods'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
app.config['SECRET_KEY'] = 'your_secret_key_here'

# Folder creation
os.makedirs(app.config['TEMP_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESULT_FOLDER'], exist_ok=True)
os.makedirs(app.config['IMAGE_FOLDER'], exist_ok=True)

# Register Blueprints
app.register_blueprint(classify_api)
app.register_blueprint(train_api)
app.register_blueprint(remove_bg_api)
app.register_blueprint(sift_api)
app.register_blueprint(similarity_api)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)