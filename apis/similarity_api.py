from flask import Blueprint, request, jsonify
from apis.auth import require_auth
from apis.helpers import load_image_from_temp
from scripts.deep_features import extract_deep_features
from scripts.sift_processor import extract_sift_descriptors, compute_sift_similarity, load_sift_database
import torch
import torch.nn.functional as F
import os

similarity_api = Blueprint('similarity_api', __name__)
sift_db = load_sift_database()

@similarity_api.route('/hybrid-similarity', methods=['POST'])
@require_auth
def hybrid_similarity():
    try:
        data = request.get_json()
        image_path = load_image_from_temp(data.get("image_path"))
        if not os.path.exists(image_path):
            return jsonify({"status": "error", "message": "Image not found"}), 400

        # Step 1: Extract deep features from query image
        query_vec = torch.tensor(extract_deep_features(image_path))

        # Step 2: Gather all image paths from the database (goods folder)
        db_folder = "goods"
        db_paths = [
            os.path.join(dp, f)
            for dp, _, filenames in os.walk(db_folder)
            for f in filenames if f.lower().endswith(('.jpg', '.png'))
        ]

        # Step 3: Calculate cosine similarity with all images
        deep_scores = []
        for path in db_paths:
            db_vec = torch.tensor(extract_deep_features(path))
            cos_sim = F.cosine_similarity(query_vec, db_vec, dim=0).item()
            rel_path = os.path.relpath(path, db_folder).replace("\\", "/")
            deep_scores.append((rel_path, cos_sim))

        # Step 4: Select top 10 based on deep similarity
        deep_scores = sorted(deep_scores, key=lambda x: x[1], reverse=True)[:10]

        # Step 5: Verify those top results using SIFT
        query_des = extract_sift_descriptors(image_path)
        sift_results = []
        for img_name, _ in deep_scores:
            db_des = sift_db.get(img_name)
            if db_des is not None:
                score = compute_sift_similarity(query_des, db_des)
                sift_results.append((img_name, score))

        # Step 6: Normalize and format top 5 results
        sift_results = sorted(sift_results, key=lambda x: x[1], reverse=True)
        max_score = sift_results[0][1] if sift_results else 1

        top_5 = [{
            "image_name": name,
            "image_path": f"goods/{name}",
            "similarity_percent": round((score / max_score) * 100, 2) if max_score > 0 else 0.0
        } for name, score in sift_results[:5]]

        return jsonify({
            "status": "success",
            "results": top_5
        })

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500
