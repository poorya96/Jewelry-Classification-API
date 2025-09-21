import os
from flask import current_app
from scripts import Jewellerydet

def load_image_from_temp(image_name):
    """
    Loads an image from the TEMP_FOLDER using its filename only.
    """
    filename = os.path.basename(image_name)
    path = os.path.join(current_app.config['TEMP_FOLDER'], filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Image not found at {path}")
    return path

def classify_jewelry_image(image_path, model_path=None):
    """
    Runs the classification model on the given image.

    Args:
        image_path (str): Full path to the input image.
        model_path (str, optional): Custom path to the .pth model. 
                                    If None, default model path is used.

    Returns:
        dict: Prediction results
    """
    # Generate default model path safely
    if model_path is None:
        base_dir = os.path.dirname(__file__)
        model_path = os.path.join(base_dir, 'scripts', 'Saved Model', 'Jewellery', 'jewelry_model.pth')

    try:
        pred_class, pred_prob, top_predictions = Jewellerydet.predict_image_api(
            model_path=model_path,
            image_path=image_path,
            return_top_k=3
        )
        return {
            "status": "success",
            "prediction": pred_class,
            "confidence": float(pred_prob),
            "top_predictions": [
                {"class": cls, "probability": float(prob)}
                for cls, prob in top_predictions
            ],
            "processed_image_path": image_path
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}
