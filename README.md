# Pop2Piano Backend API - Deployment Guide

## Architecture Overview

Since GitHub Pages only hosts static content, you'll need to deploy your backend API separately. Here are the recommended options:

### 🚀 Deployment Options

#### 1. **Hugging Face Spaces** (Recommended - Free & Easy)
- ✅ Free hosting for ML models
- ✅ GPU support available
- ✅ Automatic HTTPS
- ✅ Easy integration with GitHub

**Steps:**
1. Create a Space on [Hugging Face](https://huggingface.co/spaces)
2. Choose "Gradio" or "Docker" SDK
3. Upload your code and models
4. Get your API endpoint: `https://YOUR_USERNAME-pop2piano.hf.space`

#### 2. **Render** (Great for Flask APIs)
- ✅ Free tier available
- ✅ Auto-deploy from GitHub
- ✅ Custom domains

**Steps:**
1. Push backend code to GitHub
2. Connect to [Render](https://render.com)
3. Create new Web Service
4. Set build command: `pip install -r requirements.txt`
5. Set start command: `gunicorn app:app`

#### 3. **Railway** (Modern Platform)
- ✅ Easy deployment
- ✅ Free trial credits
- ✅ Automatic HTTPS

#### 4. **Google Cloud Run** (Scalable)
- ✅ Pay-as-you-go
- ✅ Handles large models
- ✅ Auto-scaling

## 📁 Project Structure

```
pop2piano-backend/
├── app.py                  # Main Flask application
├── requirements.txt        # Python dependencies
├── models/                 # Store your trained models
│   ├── vae_decoder.pt
│   ├── diffusion_model.pt
│   └── mert_conditioner.pt
├── examples/               # Pre-processed audio examples
│   ├── pop.wav
│   ├── rock.wav
│   ├── jazz.wav
│   └── electronic.wav
├── cache/                  # Cached processed results
├── utils/                  # Helper functions
│   ├── audio_processing.py
│   ├── model_inference.py
│   └── midi_conversion.py
└── Dockerfile             # For containerized deployment
```

## 🔧 Setup Instructions

### Local Development

```bash
# Clone repository
git clone https://github.com/yourusername/pop2piano-backend
cd pop2piano-backend

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Add your models to models/ directory
# Add example audio to examples/ directory

# Run locally
python app.py
```

The API will be available at `http://localhost:5000`

### Testing the API

```bash
# Health check
curl http://localhost:5000/api/health

# List examples
curl http://localhost:5000/api/examples

# Process audio (with test file)
curl -X POST http://localhost:5000/api/process \
  -H "Content-Type: application/json" \
  -d '{"audio": "BASE64_ENCODED_WAV", "difficulty": 2}'
```

## 🌐 Connecting Frontend (GitHub Pages) to Backend

Update your frontend JavaScript to point to your deployed backend:

```javascript
// In your index.html
const API_URL = 'https://your-backend-url.com/api';

// Example: Process audio
async function processAudio(audioBase64, difficulty) {
    const response = await fetch(`${API_URL}/process`, {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
        },
        body: JSON.stringify({
            audio: audioBase64,
            difficulty: difficulty,
            max_duration: 30
        })
    });
    
    return await response.json();
}
```

## 📦 Dockerfile for Deployment

```dockerfile
FROM python:3.10-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY . .

# Expose port
EXPOSE 5000

# Run application
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--timeout", "300", "app:app"]
```

## 🔐 Environment Variables

Create a `.env` file:

```env
FLASK_ENV=production
MODEL_DIR=./models
EXAMPLES_DIR=./examples
CACHE_DIR=./cache
MAX_AUDIO_DURATION=30
```

## 🎯 API Endpoints

### `GET /api/health`
Check if API is running and models are loaded.

**Response:**
```json
{
    "status": "ok",
    "device": "cuda",
    "models_loaded": true
}
```

### `GET /api/examples`
List available pre-processed examples.

**Response:**
```json
{
    "examples": [
        {"id": "pop", "name": "Pop Song", "cached": true},
        {"id": "rock", "name": "Rock Ballad", "cached": false}
    ]
}
```

### `POST /api/process`
Process uploaded audio file.

**Request:**
```json
{
    "audio": "base64_encoded_wav_data",
    "difficulty": 2,
    "max_duration": 30
}
```

**Response:**
```json
{
    "piano_audio": "base64_encoded_wav",
    "original_audio": "base64_encoded_wav",
    "piano_roll": [
        {"pitch": 60, "start": 0.5, "duration": 1.2, "velocity": 0.8}
    ],
    "duration": 30.0,
    "processing_time": 2.34,
    "num_notes": 245
}
```

### `GET /api/example/<example_id>`
Get a specific pre-processed example.

### `POST /api/stereo_mix`
Create stereo audio with piano on left, original on right.

## 🚨 Important Notes

1. **Model Loading**: Models are loaded once at startup to save time
2. **CORS**: Configured to allow requests from GitHub Pages
3. **File Size**: Consider max upload size limits (usually 16MB on free tiers)
4. **Processing Time**: GPU is recommended for real-time processing
5. **Caching**: Examples are cached to speed up repeated requests

## 📊 Performance Optimization

- Use GPU for inference (`device = "cuda"`)
- Cache processed examples
- Implement request queuing for multiple users
- Consider model quantization for faster inference
- Use CDN for serving audio files

## 🔍 Monitoring & Debugging

Add logging:
```python
import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

logger.info("Processing audio chunk %d/%d", i, len(chunks))
```

## 📝 TODO: Integration with Your Models

Replace the mock functions in `app.py` with your actual model code:

1. **Load Models**: Update `load_models()` function
2. **MERT Conditioning**: Implement in `process_chunk()`
3. **Diffusion Sampling**: Add your diffusion model inference
4. **VAE Decoding**: Use your trained decoder
5. **Piano Synthesis**: Implement proper MIDI-to-audio synthesis

## 🤝 Contributing

This backend is designed to be modular. You can easily:
- Add new audio preprocessing methods
- Implement different difficulty level algorithms
- Add more sophisticated piano synthesis
- Integrate with different frontend frameworks

## 📄 License

[Your License Here]

## 🆘 Support

For issues or questions:
- Open an issue on GitHub
- Contact: [Your Email]
- Documentation: [Your Docs URL]