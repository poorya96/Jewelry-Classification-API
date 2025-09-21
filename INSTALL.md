# Installation Guide

## Quick Setup

### 1. Prerequisites

- Python 3.13
- Git
- CUDA 12.6 (optional, for GPU acceleration)

### 2. Installation Steps

```bash
# Clone the repository
git clone <your-repo-url>
cd jewelry-classification-api

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Create necessary directories
mkdir temp results goods dataset
mkdir -p scripts/saved_model/jewellery
```

### 3. Model Setup

Since model files are excluded from Git (they're too large), you have a few options:

#### Option A: Download Pre-trained Models

If you have pre-trained models available:

1. Place `.pth` files in `scripts/saved_model/jewellery/`
2. Place `class_names.json` in the same directory

#### Option B: Train Your Own Models

1. Prepare your jewelry dataset in the `dataset/` folder
2. Organize images by category (each folder = one class)
3. Use the training API endpoint to train models

### 4. Run the Application

```bash
python app.py
```

The API will be available at `http://localhost:5000`

## Troubleshooting

### Common Issues

1. **CUDA/GPU Issues**

   - If you don't have a compatible GPU, the models will run on CPU
   - For CPU-only installation, you can install the CPU version of PyTorch

2. **Memory Issues**

   - Large model files require sufficient RAM
   - Consider using smaller batch sizes during training

3. **Port Already in Use**
   - Change the port in `app.py` if 5000 is occupied
   - Or kill the process using port 5000

### Environment Variables

You can set these environment variables for configuration:

- `FLASK_ENV=development` for development mode
- `FLASK_PORT=5000` to change the port

## Next Steps

1. Set up your JWT authentication system
2. Prepare your jewelry image dataset
3. Test the API endpoints with sample images
4. Train models with your specific jewelry categories
