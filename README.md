# Jewelry Classification API

A Flask-based REST API for jewelry image classification, background removal, and similarity matching using deep learning models.

## Features

- **Image Classification**: Classify jewelry images into different categories using EfficientNet-B0
- **Background Removal**: Remove backgrounds from jewelry images using rembg
- **SIFT Feature Extraction**: Extract SIFT features for image analysis
- **Similarity Matching**: Find similar jewelry images based on features
- **Model Training**: Train custom jewelry classification models
- **JWT Authentication**: Secure API endpoints with token-based authentication

## Project Structure

```
├── app.py                  # Main Flask application
├── requirements.txt        # Python dependencies
├── README.md              # Project documentation
├── .gitignore             # Git ignore rules
├── apis/                  # API endpoint modules
│   ├── auth.py            # Authentication middleware
│   ├── classify_api.py    # Image classification endpoints
│   ├── helpers.py         # Utility functions
│   ├── remove_bg_api.py   # Background removal endpoints
│   ├── sift_api.py        # SIFT feature extraction endpoints
│   ├── similarity_api.py  # Image similarity endpoints
│   └── train_api.py       # Model training endpoints
├── scripts/               # Core processing scripts
│   ├── Jewellerydet.py    # Jewelry detection and classification
│   ├── deep_features.py   # Deep feature extraction
│   ├── removebg.py        # Background removal processing
│   ├── sift_processor.py  # SIFT feature processing
│   └── saved_model/       # Trained model storage (excluded from git)
├── dataset/               # Training dataset (excluded from git)
├── goods/                 # Image storage (excluded from git)
├── results/               # Processing results (excluded from git)
└── temp/                  # Temporary files (excluded from git)
```

## Installation

### Prerequisites

- Python 3.13
- CUDA 12.6 (for GPU acceleration)
- Git

### Setup

1. **Clone the repository**

   ```bash
   git clone <your-repo-url>
   cd jewelry-classification-api
   ```

2. **Create virtual environment**

   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # Linux/Mac
   source venv/bin/activate
   ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

4. **Create necessary directories**

   ```bash
   mkdir temp results goods dataset
   ```

5. **Set up model files** (if you have pre-trained models)
   ```bash
   mkdir -p scripts/saved_model/jewellery
   # Place your .pth model files and class_names.json here
   ```

## Configuration

The application uses the following configuration:

- **Host**: `0.0.0.0`
- **Port**: `5000`
- **Max file size**: 16MB
- **Secret key**: Set in `app.py` (change for production)

## API Endpoints

### Authentication

All endpoints require JWT authentication. Include the token in the Authorization header:

```
Authorization: Bearer <your-jwt-token>
```

### Available Endpoints

#### 1. Classification

- **POST** `/classify`
  - Classify jewelry images into categories
  - Body: `{"image_path": "path/to/image"}`
  - Response: `{"status": "success", "predicted_class": "category_name"}`

#### 2. Background Removal

- **POST** `/remove-bg`
  - Remove background from jewelry images
  - Body: `{"image_path": "path/to/image"}`
  - Response: Processed image with transparent background

#### 3. SIFT Features

- **POST** `/sift`
  - Extract SIFT features from images
  - Body: `{"image_path": "path/to/image"}`
  - Response: SIFT keypoints and descriptors

#### 4. Similarity

- **POST** `/similarity`
  - Find similar jewelry images
  - Body: `{"image_path": "path/to/query_image"}`
  - Response: List of similar images with similarity scores

#### 5. Training

- **POST** `/train`
  - Train new classification models
  - Body: Training configuration parameters
  - Response: Training progress and results

## Usage Examples

### Python Client Example

```python
import requests
import json

# API base URL
BASE_URL = "http://localhost:5000"

# Authentication token (get this from your auth system)
TOKEN = "your-jwt-token"

headers = {
    "Authorization": f"Bearer {TOKEN}",
    "Content-Type": "application/json"
}

# Classify an image
response = requests.post(
    f"{BASE_URL}/classify",
    headers=headers,
    json={"image_path": "path/to/jewelry/image.jpg"}
)

result = response.json()
print(f"Predicted class: {result['predicted_class']}")
```

### cURL Example

```bash
curl -X POST http://localhost:5000/classify \
  -H "Authorization: Bearer your-jwt-token" \
  -H "Content-Type: application/json" \
  -d '{"image_path": "path/to/jewelry/image.jpg"}'
```

## Model Information

The system uses **EfficientNet-B0** as the base architecture for jewelry classification:

- Pre-trained on ImageNet
- Fine-tuned on jewelry dataset
- Supports multiple jewelry categories
- Input image size: 224x224 pixels

## Development

### Running in Development Mode

```bash
python app.py
```

The API will be available at `http://localhost:5000`

### Adding New Categories

1. Add images to the `goods/` directory in category folders
2. Use the training endpoint to retrain the model
3. Update `class_names.json` with new categories

### Testing

Place test images in the appropriate directories and use the API endpoints to verify functionality.

## Production Deployment

For production deployment:

1. **Change the secret key** in `app.py`
2. **Set up proper authentication** system
3. **Use a production WSGI server** like Gunicorn:
   ```bash
   pip install gunicorn
   gunicorn -w 4 -b 0.0.0.0:5000 app:app
   ```
4. **Set up reverse proxy** (nginx recommended)
5. **Configure SSL/TLS** certificates
6. **Set up proper logging** and monitoring

## Dependencies

Key dependencies:

- **Flask 3.1.0**: Web framework
- **PyTorch 2.6.0**: Deep learning framework
- **torchvision 0.21.0**: Computer vision utilities
- **Pillow 11.1.0**: Image processing
- **rembg 2.0.65**: Background removal
- **PyJWT 2.8.0**: JWT authentication
- **numpy 2.2.4**: Numerical computing
- **albumentations 2.0.5**: Image augmentation

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## License

[Add your license information here]

## Support

For issues and questions:

- Create an issue on GitHub
- [Add contact information if desired]

## Changelog

### Version 1.0.0

- Initial release
- Basic jewelry classification
- Background removal functionality
- SIFT feature extraction
- Similarity matching
- JWT authentication
