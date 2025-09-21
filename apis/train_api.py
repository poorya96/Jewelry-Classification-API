from flask import Blueprint, request, jsonify
from apis.auth import require_auth
from scripts import Jewellerydet

train_api = Blueprint('train_api', __name__)

@train_api.route('/train-jewelry-model', methods=['POST'])
@require_auth
def train_model():
    try:
        data = request.get_json()
        train_dir = data.get('train_dir', './dataset/training')
        test_dir = data.get('test_dir', './dataset/test')
        num_epochs = int(data.get('num_epochs', 5))
        batch_size = int(data.get('batch_size', 16))
        learning_rate = float(data.get('learning_rate', 0.001))

        model, history, class_names = Jewellerydet.train_model_api(
            train_dir, test_dir, num_epochs, batch_size, learning_rate
        )

        return jsonify({
            'status': 'success',
            'message': 'Model trained successfully',
            'classes': class_names,
            'history': {
                'train_loss': history['train_loss'],
                'val_loss': history['val_loss'],
                'train_acc': history['train_acc'],
                'val_acc': history['val_acc'],
            }
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500
