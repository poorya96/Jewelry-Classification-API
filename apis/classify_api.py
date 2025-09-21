from flask import Blueprint, request, jsonify
from apis.auth import require_auth
from apis.helpers import load_image_from_temp, classify_jewelry_image
import os

classify_api = Blueprint('classify_api', __name__)

@classify_api.route('/classify', methods=['POST'])
@require_auth
def classify_jewelry():
    try:
        data = request.get_json()
        image_path = load_image_from_temp(data.get('image_path'))

        # Use fixed model path since model is pre-trained
        model_path = os.path.join('scripts', 'saved_model', 'Jewellery', 'jewelry_model.pth')

        # Classify image using loaded model and dataset from goods folder
        result = classify_jewelry_image(image_path, model_path=model_path)

        # Return only the top prediction class name to the client
        if result['status'] == 'success':
            return jsonify({
                'status': 'success',
                'predicted_class': result['prediction']  # First and top class only
            })
        else:
            return jsonify(result), 500

    except FileNotFoundError as e:
        return jsonify({'status': 'error', 'message': str(e)}), 404
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500
