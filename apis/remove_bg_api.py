from flask import Blueprint, request, jsonify, send_file, current_app
from apis.auth import require_auth
from apis.helpers import load_image_from_temp
import os
from scripts import removebg

remove_bg_api = Blueprint('remove_bg_api', __name__)

@remove_bg_api.route('/remove-background', methods=['POST'])
@require_auth
def remove_background_api():
    try:
        data = request.get_json()
        image_path = load_image_from_temp(data.get('image_path'))

        input_filename = os.path.splitext(os.path.basename(image_path))[0]
        output_filename = f"{input_filename}-no-bg.png"
        output_path = os.path.join(current_app.config['TEMP_FOLDER'], output_filename)

        removebg.remove_background(image_path, output_path)  # no margin passed

        return send_file(output_path, mimetype='image/png')

    except FileNotFoundError as e:
        return jsonify({'status': 'error', 'message': str(e)}), 404
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

@remove_bg_api.route('/remove-background-batch', methods=['POST'])
@require_auth
def remove_background_batch():
    try:
        data = request.get_json()
        folder_path = data.get('folder_path')

     
        if not folder_path or not os.path.exists(folder_path):
            return jsonify({'status': 'error', 'message': 'Folder not found'}), 404

        processed_files = []
        for root, _, files in os.walk(folder_path):
            for file in files:
                if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    input_path = os.path.join(root, file)
                    base_name = os.path.splitext(file)[0]
                    output_path = os.path.join(root, f"{base_name}-no-bg.png")

                    try:
                        removebg.remove_background(input_path, output_path)
                        processed_files.append({
                            "input": input_path,
                            "output": output_path,
                            "status": "success"
                        })
                    except Exception as e:
                        processed_files.append({
                            "input": input_path,
                            "error": str(e),
                            "status": "failed"
                        })

        return jsonify({
            'status': 'done',
            'total': len(processed_files),
            'results': processed_files
        })

    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500