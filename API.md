# API Documentation

## Authentication

All API endpoints require JWT authentication. Include the token in the Authorization header:

```http
Authorization: Bearer <your-jwt-token>
```

## Base URL

```
http://localhost:5000
```

## Endpoints

### 1. Image Classification

**Endpoint:** `POST /classify`

**Description:** Classify jewelry images into predefined categories.

**Request Body:**

```json
{
  "image_path": "path/to/jewelry/image.jpg"
}
```

**Response:**

```json
{
  "status": "success",
  "predicted_class": "ring"
}
```

**Error Response:**

```json
{
  "status": "error",
  "message": "Error description"
}
```

---

### 2. Background Removal

**Endpoint:** `POST /remove-bg`

**Description:** Remove background from jewelry images.

**Request Body:**

```json
{
  "image_path": "path/to/jewelry/image.jpg"
}
```

**Response:**

- Returns processed image with transparent background
- Image is saved to the results folder

---

### 3. SIFT Feature Extraction

**Endpoint:** `POST /sift`

**Description:** Extract SIFT (Scale-Invariant Feature Transform) features from images.

**Request Body:**

```json
{
  "image_path": "path/to/jewelry/image.jpg"
}
```

**Response:**

```json
{
    "status": "success",
    "keypoints": [...],
    "descriptors": [...],
    "feature_count": 150
}
```

---

### 4. Image Similarity

**Endpoint:** `POST /similarity`

**Description:** Find similar jewelry images based on features.

**Request Body:**

```json
{
  "image_path": "path/to/query/image.jpg",
  "top_k": 5
}
```

**Response:**

```json
{
  "status": "success",
  "similar_images": [
    {
      "image_path": "path/to/similar1.jpg",
      "similarity_score": 0.95
    },
    {
      "image_path": "path/to/similar2.jpg",
      "similarity_score": 0.87
    }
  ]
}
```

---

### 5. Model Training

**Endpoint:** `POST /train`

**Description:** Train new jewelry classification models.

**Request Body:**

```json
{
  "dataset_path": "path/to/dataset",
  "epochs": 50,
  "learning_rate": 0.001,
  "batch_size": 32,
  "model_name": "custom_jewelry_model"
}
```

**Response:**

```json
{
  "status": "success",
  "training_id": "train_123456",
  "message": "Training started"
}
```

## HTTP Status Codes

- `200 OK`: Request successful
- `400 Bad Request`: Invalid request parameters
- `401 Unauthorized`: Invalid or missing JWT token
- `404 Not Found`: Requested resource not found
- `500 Internal Server Error`: Server error

## Error Handling

All endpoints return consistent error responses:

```json
{
  "status": "error",
  "message": "Detailed error description",
  "error_code": "ERROR_CODE"
}
```

Common error codes:

- `INVALID_TOKEN`: JWT token is invalid or expired
- `FILE_NOT_FOUND`: Specified image file does not exist
- `MODEL_NOT_LOADED`: Classification model could not be loaded
- `PROCESSING_ERROR`: Error during image processing

## Rate Limiting

- Maximum file size: 16MB
- Concurrent requests: Limited by server capacity
- No specific rate limiting implemented (consider adding for production)

## Example Usage

### Python Example

```python
import requests
import json

BASE_URL = "http://localhost:5000"
TOKEN = "your-jwt-token"

headers = {
    "Authorization": f"Bearer {TOKEN}",
    "Content-Type": "application/json"
}

# Classify an image
response = requests.post(
    f"{BASE_URL}/classify",
    headers=headers,
    json={"image_path": "goods/rings/ring001.jpg"}
)

if response.status_code == 200:
    result = response.json()
    print(f"Predicted class: {result['predicted_class']}")
else:
    print(f"Error: {response.json()}")
```

### JavaScript/Node.js Example

```javascript
const axios = require("axios");

const BASE_URL = "http://localhost:5000";
const TOKEN = "your-jwt-token";

const headers = {
  Authorization: `Bearer ${TOKEN}`,
  "Content-Type": "application/json",
};

async function classifyImage(imagePath) {
  try {
    const response = await axios.post(
      `${BASE_URL}/classify`,
      {
        image_path: imagePath,
      },
      { headers }
    );

    console.log("Predicted class:", response.data.predicted_class);
  } catch (error) {
    console.error("Error:", error.response.data);
  }
}

classifyImage("goods/rings/ring001.jpg");
```

### cURL Example

```bash
curl -X POST http://localhost:5000/classify \
  -H "Authorization: Bearer your-jwt-token" \
  -H "Content-Type: application/json" \
  -d '{"image_path": "goods/rings/ring001.jpg"}'
```
