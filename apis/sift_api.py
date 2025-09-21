from flask import Blueprint, request, jsonify
from apis.auth import require_auth
from apis.helpers import load_image_from_temp
from scripts.sift_processor import (
    get_all_image_paths, 
    extract_sift_descriptors, 
    compute_sift_similarity,
    load_sift_database,
    build_and_save_sift_database
)
import os
import cv2
import json

sift_api = Blueprint('sift_api', __name__)

# Global cache for SIFT database
data_cache = {
    'sift_db': None
}

@sift_api.route('/sift-analyze', methods=['POST'])
@require_auth
def sift_analyze():
    try:
        # Support both raw JSON and multipart/form-data with file upload
        if request.content_type.startswith("multipart/form-data"):
            uploaded_file = request.files.get("search_file")
            if uploaded_file:
                data = json.load(uploaded_file)
            else:
                return jsonify({"status": "error", "message": "No search_file uploaded"}), 400
        else:
            data = request.get_json()

        mode = data.get("mode", "process")
        image_path = load_image_from_temp(data.get("image_path")) if data.get("image_path") else None

        # Mode: build (generate and save SIFT descriptors database)
        if mode == "build":
            build_and_save_sift_database("goods")
            data_cache['sift_db'] = load_sift_database()
            return jsonify({
                'status': 'success',
                'mode': 'build',
                'message': 'SIFT database built and saved successfully.'
            })

        # For 'process' and 'similarity', image_path is required
        if not image_path or not os.path.exists(image_path):
            return jsonify({'status': 'error', 'message': 'Valid image_path is required'}), 400

        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            return jsonify({'status': 'error', 'message': 'Invalid or unreadable image'}), 400

        # Mode: process (just count keypoints)
        if mode == "process":
            sift = cv2.SIFT_create()
            keypoints, _ = sift.detectAndCompute(image, None)
            return jsonify({
                'status': 'success',
                'mode': 'process',
                'message': f'{len(keypoints)} keypoints detected.'
            })

        # Mode: similarity (compare with database)
        elif mode == "similarity":
            query_des = extract_sift_descriptors(image_path)
            search_subdir = data.get("search_subdir")
            search_images = data.get("search_images")

            if data_cache['sift_db'] is None:
                data_cache['sift_db'] = load_sift_database()
            if not data_cache['sift_db']:
                return jsonify({'status': 'error', 'message': 'SIFT database not available. Use mode=build first.'}), 400

            # Filter database based on search_images or search_subdir
            if search_images:
                filtered_db = {
                    name: des for name, des in data_cache['sift_db'].items()
                    if name in search_images
                }
            elif search_subdir:
                filtered_db = {
                    name: des for name, des in data_cache['sift_db'].items()
                    if name.startswith(f"{search_subdir}/")
                }
            else:
                filtered_db = data_cache['sift_db']

            similarities = []
            for img_name, db_des in filtered_db.items():
                score = compute_sift_similarity(query_des, db_des)
                similarities.append((img_name, os.path.join("goods", img_name).replace("\\", "/"), score))

            similarities = sorted(similarities, key=lambda x: x[2], reverse=True)
            max_score = similarities[0][2] if similarities else 1

            top_5 = [{
                'image_name': name,
                'image_path': path,
                'similarity_percent': round((score / max_score) * 100, 2) if max_score > 0 else 0.0
            } for name, path, score in similarities[:5]]

            return jsonify({
                'status': 'success',
                'mode': 'similarity',
                'search_subdir': search_subdir,
                'search_images': search_images,
                'results': top_5
            })

        else:
            return jsonify({'status': 'error', 'message': f'Unsupported mode: {mode}'}), 400

    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500