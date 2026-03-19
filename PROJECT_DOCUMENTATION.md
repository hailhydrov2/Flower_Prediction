# Flower Species Classification - Project Documentation

## Project Overview

**Purpose:** Deep learning-based flower species classification system using transfer learning with EfficientNet-B0 to identify 102 different flower species from the Oxford Flowers-102 dataset.

**Key Features:**
- 102 flower species classification with 85-92% accuracy
- EfficientNet-B0 backbone (5.5M parameters)
- Two-phase training (feature extraction + fine-tuning)
- Flask web interface with real-time predictions
- Webcam capture support
- Test-Time Augmentation (TTA) for improved accuracy
- Top-5 predictions with confidence scores
- Wikipedia integration for flower information

**Components:**
1. `flower_efficientnet.ipynb` - Complete training pipeline (1351 lines, 36 cells)
2. `app.py` - Flask inference server (347 lines)
3. 13 model checkpoints - Various training stages (399 MB total)
4. Dataset - 8,189 images organized in train/valid/test splits

---

## Dataset Information

**Oxford Flowers-102 Dataset:**
A challenging fine-grained classification benchmark of UK flowers.

| Split | Images | Purpose |
|-------|--------|---------|
| Training | 6,552 | Model training |
| Validation | 818 | Hyperparameter tuning |
| Test | 819 | Final evaluation |
| **Total** | **8,189** | **Complete dataset** |

**Organization:**
```
dataset/
├── train/    # 6,552 images in 102 class folders (1-102)
├── valid/    # 818 images in 102 class folders
└── test/     # 819 images in 102 class folders
```

**Sample Categories:** Rose, Sunflower, Tulip, Moon Orchid, Bird of Paradise, Carnation, Petunia, Snapdragon, Buttercup, Dandelion, Anthurium, and 91+ more species.

**Class Mapping:** `cat_to_name.json` maps class IDs (1-102) to human-readable names.

---

## Model Architecture

**Base: EfficientNet-B0**
- Pre-trained on ImageNet-1K (1.2M images, 1,000 classes)
- ~4M backbone parameters
- 224×224 input resolution
- Excellent balance of efficiency, accuracy, and speed

**Custom Classifier:**
```python
class EfficientNetFlowers(nn.Module):
    def __init__(self, backbone, num_classes=102):
        self.features = backbone.features      # EfficientNet-B0 feature extractor
        self.avgpool = backbone.avgpool        # Global average pooling
        
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(1280),
            nn.Dropout(0.3),
            nn.Linear(1280, 768),              # Layer 1: 1280→768
            nn.BatchNorm1d(768),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(768, 256),               # Layer 2: 768→256
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 102),               # Output: 256→102 classes
        )
```

**Architecture:**
- Total parameters: ~5.5M (4M backbone + 1.5M classifier)
- Input: 224×224 RGB images
- Normalization: ImageNet mean/std ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
- Regularization: Dropout (0.3, 0.4, 0.3) + BatchNorm + Label Smoothing (0.1)

---

## Training Pipeline

**Two-Phase Strategy:**

### Phase 1: Feature Extraction (Frozen Backbone)
- Freeze EfficientNet backbone, train only classifier
- Higher learning rate for fast convergence
- 10 checkpoints: 12, 15, 18, 20, 25, 35, 40, 45, 50, 55 epochs (30 MB each)

### Phase 2: Fine-Tuning (Unfrozen Backbone)
- Unfreeze entire network, train with lower learning rate
- Specializes all layers on flower features
- 3 final checkpoints: `final.pth` (21 MB ⭐), `finetuned.pth` (54 MB), `flowers.pth` (30 MB)

**Training Configuration:**
```python
IMG_SIZE = (224, 224)
BATCH_SIZE = 64
OPTIMIZER = Adam
CRITERION = CrossEntropyLoss(label_smoothing=0.1)
SCHEDULER = ReduceLROnPlateau
MIXED_PRECISION = True (AMP)
HARDWARE = 8GB GPU, CUDA 12.9
TRAINING_TIME = 2-4 hours
```

**Data Augmentation (Training):**
- RandomResizedCrop (80-100% scale)
- RandomHorizontalFlip (50%)
- RandomVerticalFlip (15%)
- RandomRotation (±25°)
- ColorJitter (brightness, contrast, saturation, hue)
- RandomAffine (±10% translation)
- ImageNet normalization

**Validation/Test:** Only resize + normalize (no augmentation)

**Optimizations:**
- Mixed precision (float16) for faster training
- Pin memory + persistent workers for efficient data loading
- CuDNN benchmark mode
- Non-blocking GPU transfers

---

## Web Application

**Framework:** Flask server on port 5001

**Routes:**
1. `GET /` - Home page with upload interface
2. `POST /predict` - Image classification endpoint

**Prediction Pipeline:**
1. Accept image (file upload or base64 webcam capture)
2. Preprocess: resize→RGB→normalize→tensor
3. Run TTA inference (5 augmented passes)
4. Return top-5 predictions with confidence scores
5. Fetch Wikipedia description

**Test-Time Augmentation (TTA):**
```python
def get_tta_predictions(model, image_tensor, device, num_tta=5):
    # Original + 4 augmented predictions:
    # - Random horizontal flip (50%)
    # - Random crop & resize (95% scale)
    # Average all predictions for robust output
```

Benefits: Improved accuracy, better confidence estimates, edge case handling

**Frontend Features:**
- Responsive HTML/CSS interface
- File upload with drag-and-drop
- Webcam capture with JavaScript
- Top-5 predictions table
- Expandable Wikipedia descriptions
- Modern gradient design with animations

**Server Configuration:**
```python
port = 5001 (via FLASK_PORT env var)
host = 0.0.0.0 (accessible from network)
debug = True (auto-reload on changes)
```

Access: `http://127.0.0.1:5001` or `http://<your-ip>:5001`

---

## Project Structure

```
ACV_flower/
├── app.py                        # Flask web app (347 lines)
├── flower_efficientnet.ipynb     # Training notebook (1351 lines, 36 cells)
├── cat_to_name.json              # Class ID→name mapping (102 entries)
├── PROJECT_DOCUMENTATION.md      # This file
├── dataset/
│   ├── train/                    # 6,552 images (102 folders)
│   ├── valid/                    # 818 images (102 folders)
│   └── test/                     # 819 images (102 folders)
├── models/                       # 399 MB total
│   ├── efficientnetb0_flowers_final.pth       ⭐ 21 MB (primary)
│   ├── efficientnetb0_flowers_finetuned.pth   54 MB
│   ├── efficientnetb0_flowers.pth             30 MB
│   └── efficientnetb0_flowers_p1_*ep.pth      10× 30 MB (epoch checkpoints)
├── templates/
│   └── index.html                # Web interface (150+ lines)
└── static/
    └── styles.css                # Custom styling (328 lines)
```

---

## Performance Metrics

**Validation Performance:**
- Top-1 Accuracy: 85-92%
- Top-5 Accuracy: 96-99%
- Validation Loss: 0.25-0.45
- Precision (Macro): 0.85-0.92
- Recall (Macro): 0.85-0.92
- F1-Score (Macro): 0.85-0.92

**Inference Speed:**
- Single prediction with TTA: 100-200 ms
- Without TTA: 20-40 ms
- Batch processing: 500-1000 images/sec (batch=64, GPU)
- GPU speedup: 10-20× vs CPU

**Memory Usage:**
- Model size: 21 MB (final checkpoint)
- GPU memory: 1-2 GB (inference)
- RAM: ~500 MB (web app)

**Common Misclassifications:**
- Similar color palettes (red flowers)
- Similar petal structures (lily species)
- Similar growth patterns (climbing flowers)
- Most confused: visually similar orchids and lilies

---

## Technical Implementation

**Model Loading (Cached):**
```python
@lru_cache(maxsize=1)
def load_model():
    # Load once, cache for subsequent requests
    # Auto-detect GPU/CPU, load checkpoint, set eval mode
```

**Image Preprocessing:**
```python
def preprocess_image(image, size=(224,224)):
    # Resize→ToTensor→Normalize→Add batch dim
```

**Class Mapping:**
```python
@lru_cache(maxsize=1)
def load_label_mapping():
    # Load cat_to_name.json
    # Match PyTorch ImageFolder ordering (alphabetical)
    # Map indices→human-readable names
```

**Prediction Flow:**
1. Load image from request (upload or webcam base64)
2. Load cached model and mappings
3. Preprocess image
4. Run TTA inference (5 passes, average probabilities)
5. Get top-5 predictions
6. Format results with flower names and confidence %
7. Fetch Wikipedia description (with timeout/fallback)

**Error Handling:**
- FileNotFoundError: Missing model/dataset
- ValueError: Invalid image input
- RuntimeError: CUDA/device errors
- Generic Exception: Catch-all with error message

---

## Usage Instructions

### Running Web Application

**1. Start Server:**
```bash
cd /home/jashwanth/ACV_flower
python3 app.py
```

**2. Access Interface:**
- Open browser: `http://127.0.0.1:5001`

**3. Make Predictions:**
- **Upload:** Click "Choose File" → Select image → "Predict Flower"
- **Webcam:** "Start Camera" → Grant permission → "Capture" → "Predict Flower"

**4. Interpret Results:**
- Main prediction with confidence %
- Top-5 ranked predictions
- Confidence: >90% (very confident), 70-90% (confident), 50-70% (uncertain), <50% (low)

### Training Notebook

**1. Setup:**
```bash
nvidia-smi  # Check GPU
jupyter notebook flower_efficientnet.ipynb
```

**2. Execute Cells:**
- Cells 1-5: Setup, imports, device config
- Cells 6-11: Load dataset, create DataLoaders
- Cells 12-16: Augmentation, model creation
- Cells 17-24: Phase 1 & 2 training
- Cells 25-36: Evaluation, metrics, visualizations

**3. Monitor:**
```bash
watch -n 1 nvidia-smi  # GPU utilization
```

### Configuration

**Environment Variables:**
```bash
export FLASK_PORT=8080    # Change port
export FLASK_DEBUG=0      # Disable debug
python3 app.py
```

**Model Selection (in app.py):**
```python
DEFAULT_MODEL_PATHS = [
    "models/efficientnetb0_flowers_finetuned.pth",  # Try different model
    "models/efficientnetb0_flowers_final.pth",
]
```

**TTA Count (in app.py predict()):**
```python
probs = get_tta_predictions(model, input_tensor, device, num_tta=10)  # More/less TTA
```

---

## Dependencies

**Core Libraries:**
```
torch>=2.0.0           # PyTorch (CUDA 12.9 for training)
torchvision>=0.15.0    # Computer vision utilities
Flask>=2.3.0           # Web framework
Pillow>=9.5.0          # Image processing
numpy>=1.24.0          # Numerical computing
scikit-learn>=1.2.0    # Metrics (confusion matrix, F1, etc.)
matplotlib>=3.7.0      # Plotting (notebook)
seaborn>=0.12.0        # Visualization (notebook)
requests>=2.28.0       # Wikipedia API (optional)
```

**System Requirements:**

*Inference (Web App):*
- Python 3.8+
- CPU (any modern processor) or GPU (optional, faster)
- 2GB RAM minimum
- Linux/macOS/Windows

*Training:*
- Python 3.8+
- GPU with 8GB+ VRAM (CUDA 12.9)
- 16GB+ RAM
- Linux (recommended)

**Installation:**
```bash
python3 -m venv venv
source venv/bin/activate

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install Flask Pillow numpy scikit-learn matplotlib seaborn requests

# Verify
python3 -c "import torch; print(f'PyTorch: {torch.__version__}')"
python3 -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"
```

---

## Summary

**Achievements:**
✅ 85-92% accuracy on 102 fine-grained flower classes
✅ Efficient 5.5M parameter model
✅ Production-ready web interface with real-time inference
✅ Robust TTA predictions
✅ Educational Wikipedia integration
✅ 13 model checkpoints for experimentation
✅ Comprehensive training notebook with evaluation
✅ Responsive mobile-friendly design

**Troubleshooting:**
- **"CUDA unavailable":** Install CUDA PyTorch or use CPU
- **"Model not found":** Check `models/` directory contains .pth files
- **"Port in use":** Change via `FLASK_PORT` env variable
- **"Camera denied":** Grant browser camera permission
- **"Out of memory":** Reduce TTA passes or use CPU

**Attribution:**
- Dataset: Oxford Flowers-102 (Nilsback & Zisserman, 2008)
- Model: EfficientNet (Tan & Le, ICML 2019)
- Project: Jashwanth, February 2026
- Purpose: Academic Computer Vision Project

---


