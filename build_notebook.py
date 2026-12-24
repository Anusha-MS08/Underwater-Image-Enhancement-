import json
import os

def create_notebook():
    cells = []

    def md(text):
        cells.append({
            "cell_type": "markdown",
            "metadata": {},
            "source": text.strip().splitlines(True)
        })

    def code(text):
        cells.append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": text.strip().splitlines(True)
        })

    # ==========================================
    # HEADER & INTRO
    # ==========================================
    md(r"""# 🌊 Underwater Image Enhancement using a Deep CNN (UIEB Dataset)
### *A Beginner-Friendly, End-to-End Deep Learning Tutorial for Google Colab*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)

---

### 📖 What is this Project About?
Taking photographs underwater is notoriously difficult. Light behaves very differently in water compared to air:
1. **Color Absorption:** Water absorbs longer wavelengths of light (red, orange, yellow) within the first 3 to 5 meters. This leaves underwater images with an overwhelming **greenish or bluish tint**.
2. **Scattering & Haze:** Floating particles (plankton, minerals) scatter light, causing the scene to look like it was taken in heavy fog or smoke.
3. **Low Contrast & Blurriness:** Shadows and fine details (like coral textures and fish scales) get washed out.

### 🎯 Our Mission
Rather than manually tuning brightness or color sliders in Photoshop, we will build and train a **Convolutional Neural Network (CNN)**. 
- **Input:** Degraded, hazy, greenish underwater photograph $(256 \times 256 \times 3)$
- **Output:** Restored, vibrant, clear photograph with natural colors $(256 \times 256 \times 3)$

We will use the famous **UIEB (Underwater Image Enhancement Benchmark)** dataset, which contains **890 paired real-world underwater images**:
- `raw-890/`: Original degraded underwater images.
- `reference-890/`: High-quality reference images selected by 500+ human volunteers as the best visual restorations.

---

### 🗺️ Tutorial Roadmap
1. **Step 1:** Hardware Check & Setting Up the Environment (GPU acceleration)
2. **Step 2:** Locating & Loading the UIEB Dataset (Colab, Drive, or Local)
3. **Step 3:** Train / Validation / Test Splitting
4. **Step 4:** Exploratory Data Analysis & Visualizing Image Pairs
5. **Step 5:** Creating an Efficient Data Pipeline with `tf.data` and Augmentations
6. **Step 6:** Designing the CNN Architecture (Encoder-Decoder U-Net with Skip Connections)
7. **Step 7:** Defining Loss Functions (L1 + SSIM) and Metrics (PSNR, SSIM)
8. **Step 8:** Training the Model with Real-Time Visual Feedback Callbacks
9. **Step 9:** Analyzing Training Loss & Metric Curves
10. **Step 10:** Evaluating on Unseen Test Images (Side-by-Side Comparison)
11. **Step 11:** Interactive Inference on Custom Underwater Photos
12. **Step 12:** Saving & Exporting the Model for Production""")

    # ==========================================
    # STEP 1: ENVIRONMENT & GPU
    # ==========================================
    md(r"""---
## 🚀 Step 1: Environment Setup & Hardware Acceleration

Deep learning models perform billions of matrix multiplications. On a normal CPU, training might take hours, but on a **GPU (Graphics Processing Unit)**, it finishes in just a few minutes because GPUs execute thousands of calculations in parallel!

> **💡 In Google Colab:** Ensure hardware acceleration is enabled:
> Go to **Runtime** ➔ **Change runtime type** ➔ Select **T4 GPU** (or any GPU) ➔ Click **Save**.""")

    code(r"""import os
import glob
import random
import shutil
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models

# 1. Verify TensorFlow version and GPU availability
print(f"TensorFlow Version: {tf.__version__}")
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print(f"✅ GPU Detected: {gpus[0].name}")
    # Enable dynamic memory growth to avoid allocating all VRAM at once
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(e)
else:
    print("⚠️ No GPU detected. The notebook will run on CPU (slower). Consider switching runtime to GPU in Colab!")

# 2. Set random seeds for reproducible results
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
print(f"🔒 Random seed fixed to {SEED} for reproducibility.")""")

    # ==========================================
    # STEP 2: DATASET LOADING
    # ==========================================
    md(r"""---
## 📁 Step 2: Locating and Preparing the UIEB Dataset

The dataset consists of two corresponding folders:
- `raw-890`: Contains 890 raw underwater PNG images.
- `reference-890`: Contains the 890 paired reference enhanced PNG images with identical file names.

### How to access the dataset in Google Colab:
- **Option A (Google Drive - Recommended):** Upload your `UIEB` folder (or a zip file) to your Google Drive, then mount Google Drive using the cell below.
- **Option B (Direct Upload):** Upload a `UIEB.zip` file directly into Colab's file browser in the left sidebar.
- **Option C (Local Execution):** If you are running this notebook locally in the UIEB folder, the script detects it automatically!""")

    code(r"""# Uncomment and run this cell if your dataset is stored in Google Drive:
# from google.colab import drive
# drive.mount('/content/drive')

import zipfile

def find_dataset_directories():
    '''
    Searches common directories (Colab /content, Drive, or local folder)
    for the raw-890 and reference-890 directories.
    '''
    candidate_paths = [
        # Local or current directory
        (".", "raw-890", "reference-890"),
        ("UIEB", "raw-890", "reference-890"),
        # Google Colab root
        ("/content", "raw-890", "reference-890"),
        ("/content/UIEB", "raw-890", "reference-890"),
        # Google Drive standard paths
        ("/content/drive/MyDrive/UIEB", "raw-890", "reference-890"),
        ("/content/drive/MyDrive", "raw-890", "reference-890"),
    ]
    
    # Check if a zip file is present and auto-extract it
    for zip_candidate in ["UIEB.zip", "uieb.zip", "/content/UIEB.zip", "/content/uieb.zip"]:
        if os.path.exists(zip_candidate):
            print(f"📦 Found zip archive: {zip_candidate}. Extracting...")
            extract_to = "/content/UIEB" if os.path.exists("/content") else "."
            with zipfile.ZipFile(zip_candidate, 'r') as zip_ref:
                zip_ref.extractall(extract_to)
            print(" Extraction complete!")
            break

    for base, raw_name, ref_name in candidate_paths:
        raw_p = os.path.join(base, raw_name)
        ref_p = os.path.join(base, ref_name)
        if os.path.isdir(raw_p) and os.path.isdir(ref_p):
            return os.path.abspath(raw_p), os.path.abspath(ref_p)
            
    return None, None

RAW_DIR, REF_DIR = find_dataset_directories()

if RAW_DIR and REF_DIR:
    print(f"✅ Found Raw Images Folder:      {RAW_DIR}")
    print(f"✅ Found Reference Images Folder: {REF_DIR}")
else:
    print("❌ Could not automatically locate 'raw-890' and 'reference-890'.")
    print("👉 Please manually set RAW_DIR and REF_DIR to your dataset paths below.")
    # Fallback to local default
    RAW_DIR = os.path.abspath("raw-890")
    REF_DIR = os.path.abspath("reference-890")""")

    code(r"""# Verify pairing of files
raw_files = sorted(glob.glob(os.path.join(RAW_DIR, "*.png")))
ref_files = sorted(glob.glob(os.path.join(REF_DIR, "*.png")))

print(f"Total raw images found:      {len(raw_files)}")
print(f"Total reference images found: {len(ref_files)}")

# Build paired list by matching filenames
raw_dict = {os.path.basename(p): p for p in raw_files}
ref_dict = {os.path.basename(p): p for p in ref_files}

common_names = sorted(list(set(raw_dict.keys()) & set(ref_dict.keys())))
print(f"✅ Successfully matched image pairs: {len(common_names)}")

paired_paths = [(raw_dict[name], ref_dict[name]) for name in common_names]

# Display first 3 pairs as sanity check
for i in range(min(3, len(paired_paths))):
    print(f"  Pair {i+1}: Raw -> {os.path.basename(paired_paths[i][0])} | Ref -> {os.path.basename(paired_paths[i][1])}")""")

    # ==========================================
    # STEP 3: TRAIN / VAL / TEST SPLIT
    # ==========================================
    md(r"""---
## ✂️ Step 3: Train / Validation / Test Splitting

Why do we split data?
- **Training Set (80%):** The images the CNN learns from by updating its weights.
- **Validation Set (10%):** Monitored during training to check if the model is genuinely generalizing or simply memorizing (overfitting).
- **Test Set (10%):** Locked away in a "vault" until after training is 100% finished, giving an honest, unbiased score of how well the model works on completely unseen underwater scenes.""")

    code(r"""# Shuffle pairs with our fixed random seed
random.seed(SEED)
shuffled_pairs = paired_paths.copy()
random.shuffle(shuffled_pairs)

total_samples = len(shuffled_pairs)
train_end = int(0.80 * total_samples)
val_end = int(0.90 * total_samples)

train_pairs = shuffled_pairs[:train_end]
val_pairs = shuffled_pairs[train_end:val_end]
test_pairs = shuffled_pairs[val_end:]

print(f"📊 Dataset Splits:")
print(f"   • Training samples:   {len(train_pairs):>4} ({len(train_pairs)/total_samples*100:.1f}%)")
print(f"   • Validation samples: {len(val_pairs):>4} ({len(val_pairs)/total_samples*100:.1f}%)")
print(f"   • Testing samples:    {len(test_pairs):>4} ({len(test_pairs)/total_samples*100:.1f}%)")""")

    # ==========================================
    # STEP 4: EXPLORATORY VISUALIZATION
    # ==========================================
    md(r"""---
## 🔍 Step 4: Exploratory Data Analysis & Visual Inspection

In computer vision, **always inspect your data visually** before building any model!
Let's inspect sample pairs and plot their RGB color channel histograms to see the physical effect of water absorption.""")

    code(r"""def show_sample_pairs(pairs, num_samples=3):
    fig, axes = plt.subplots(num_samples, 2, figsize=(10, 4 * num_samples))
    if num_samples == 1:
        axes = np.expand_dims(axes, 0)
        
    for i in range(num_samples):
        raw_path, ref_path = pairs[i]
        
        raw_img = Image.open(raw_path).convert('RGB')
        ref_img = Image.open(ref_path).convert('RGB')
        
        axes[i, 0].imshow(raw_img)
        axes[i, 0].set_title(f"Raw Underwater (Degraded)\n{os.path.basename(raw_path)}", fontsize=11, color="navy")
        axes[i, 0].axis('off')
        
        axes[i, 1].imshow(ref_img)
        axes[i, 1].set_title(f"Reference Ground Truth (Enhanced)\n{os.path.basename(ref_path)}", fontsize=11, color="darkgreen")
        axes[i, 1].axis('off')
        
    plt.tight_layout()
    plt.show()

show_sample_pairs(train_pairs, num_samples=3)""")

    code(r"""def plot_rgb_histograms(raw_path, ref_path):
    '''
    Plots the distribution of Red, Green, and Blue pixel values to visualize
    how red wavelengths are suppressed in raw underwater images.
    '''
    raw_img = np.array(Image.open(raw_path).convert('RGB'))
    ref_img = np.array(Image.open(ref_path).convert('RGB'))
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    colors = ('red', 'green', 'blue')
    
    # Raw image color histogram
    for idx, col in enumerate(colors):
        axes[0].hist(raw_img[:, :, idx].ravel(), bins=64, color=col, alpha=0.5, label=col.capitalize())
    axes[0].set_title("Raw Image: Color Channel Histogram\n(Notice lack of Red!)", fontsize=11)
    axes[0].set_xlabel("Pixel Intensity (0-255)")
    axes[0].set_ylabel("Frequency")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.5)

    # Reference image color histogram
    for idx, col in enumerate(colors):
        axes[1].hist(ref_img[:, :, idx].ravel(), bins=64, color=col, alpha=0.5, label=col.capitalize())
    axes[1].set_title("Reference Image: Color Channel Histogram\n(Balanced Color Distribution)", fontsize=11)
    axes[1].set_xlabel("Pixel Intensity (0-255)")
    axes[1].set_ylabel("Frequency")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.show()

sample_raw, sample_ref = train_pairs[0]
plot_rgb_histograms(sample_raw, sample_ref)""")

    # ==========================================
    # STEP 5: DATA PIPELINE & AUGMENTATION
    # ==========================================
    md(r"""---
## ⚙️ Step 5: Building an Optimized Data Pipeline (`tf.data`)

Neural networks need images in standardized formats:
1. **Resolution Standardization:** Real images have varying dimensions (e.g. $800 \times 450$). We resize all images to **$256 \times 256$ pixels**. This is the standard sweet-spot: sharp enough to preserve fine coral textures, yet fast enough to train in minutes!
2. **Normalization:** Raw pixel values are integers from $[0, 255]$. Neural networks learn much more reliably when values are floating-point numbers scaled between $[0.0, 1.0]$.
3. **Data Augmentation:** With 712 training pairs, we want to prevent overfitting. We apply **random horizontal and vertical flips**. Because light travels through water uniformly, an inverted or mirrored underwater scene remains physically valid.
4. **Asynchronous Prefetching (`AUTOTUNE`):** While the GPU trains on batch $N$, the CPU concurrently prepares batch $N+1$ in background memory, eliminating GPU idle time!""")

    code(r"""IMG_HEIGHT = 256
IMG_WIDTH = 256
BATCH_SIZE = 16

def load_and_preprocess_image(path):
    '''Reads an image from disk, decodes it, normalizes it to [0, 1], and resizes it.'''
    image_bytes = tf.io.read_file(path)
    image = tf.io.decode_png(image_bytes, channels=3)
    image = tf.image.resize(image, [IMG_HEIGHT, IMG_WIDTH])
    image = tf.cast(image, tf.float32) / 255.0  # Normalize to [0.0, 1.0]
    return image

def load_pair(raw_path, ref_path):
    raw_img = load_and_preprocess_image(raw_path)
    ref_img = load_and_preprocess_image(ref_path)
    return raw_img, ref_img

def augment_pair(raw_img, ref_img):
    '''
    Synchronously augments both the input and ground-truth image so their
    spatial alignment matches exactly!
    '''
    # Random Horizontal Flip (50% chance)
    if tf.random.uniform(()) > 0.5:
        raw_img = tf.image.flip_left_right(raw_img)
        ref_img = tf.image.flip_left_right(ref_img)
        
    # Random Vertical Flip (50% chance)
    if tf.random.uniform(()) > 0.5:
        raw_img = tf.image.flip_up_down(raw_img)
        ref_img = tf.image.flip_up_down(ref_img)
        
    return raw_img, ref_img

def create_dataset(pairs, is_training=True):
    raw_paths = [p[0] for p in pairs]
    ref_paths = [p[1] for p in pairs]
    
    dataset = tf.data.Dataset.from_tensor_slices((raw_paths, ref_paths))
    
    # Load images in parallel using CPU threads
    dataset = dataset.map(load_pair, num_parallel_calls=tf.data.AUTOTUNE)
    
    if is_training:
        dataset = dataset.map(augment_pair, num_parallel_calls=tf.data.AUTOTUNE)
        dataset = dataset.shuffle(buffer_size=100, seed=SEED)
        
    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.prefetch(buffer_size=tf.data.AUTOTUNE)
    return dataset

# Build datasets
train_dataset = create_dataset(train_pairs, is_training=True)
val_dataset   = create_dataset(val_pairs, is_training=False)
test_dataset  = create_dataset(test_pairs, is_training=False)

print(f"✅ Data pipelines constructed:")
print(f"   • Train batches: {len(train_dataset)} batches of size {BATCH_SIZE}")
print(f"   • Val batches:   {len(val_dataset)} batches")
print(f"   • Test batches:  {len(test_dataset)} batches")""")

    code(r"""# Verify a batch from the training dataset
for raw_batch, ref_batch in train_dataset.take(1):
    print("Batch shape inspection:")
    print(f"  • Raw batch tensor shape:       {raw_batch.shape} (Batch, Height, Width, Channels)")
    print(f"  • Reference batch tensor shape: {ref_batch.shape}")
    print(f"  • Pixel range: [{raw_batch.numpy().min():.2f}, {raw_batch.numpy().max():.2f}]")""")

    # ==========================================
    # STEP 6: CNN ARCHITECTURE
    # ==========================================
    md(r"""---
## 🧠 Step 6: Designing the CNN Architecture

### Why a Standard Classification CNN Doesn't Work
In classification tasks (e.g. Cat vs. Dog), a CNN repeatedly shrinks the image until only a single label remains:
$$\text{Image } (256 \times 256 \times 3) \longrightarrow \text{Convolutions} \longrightarrow \text{Vector } (1 \times 1) \longrightarrow \text{"Dog"}$$

In **Underwater Image Enhancement**, our target is **another image**:
$$\text{Degraded Image } (256 \times 256 \times 3) \longrightarrow \text{CNN} \longrightarrow \text{Enhanced Image } (256 \times 256 \times 3)$$

### The Solution: An Encoder-Decoder Network with Skip Connections (U-Net)
We design a **Symmetric Convolutional Network** with three key stages:

```
  Input (256x256x3)
        │
   [Conv Block 1] ───────────── Skip Connection 1 ────────────┐
        │ MaxPool (Downsample to 128x128)                     │
   [Conv Block 2] ────── Skip Connection 2 ─────┐              │
        │ MaxPool (Downsample to 64x64)         │              │
   [Bottleneck] (Deep feature representation)   │              │
        │ UpSampling (Upsample to 128x128)      │              │
    [Concat] <──────────────────────────────────┘              │
   [Conv Block 3] (Reconstructs intermediate features)         │
        │ UpSampling (Upsample to 256x256)                     │
    [Concat] <─────────────────────────────────────────────────┘
   [Conv Block 4] (Restores fine spatial edges)
        │
   [Conv 1x1 + Sigmoid]
        │
  Output: Enhanced Image (256x256x3)
```

### 🌟 Why Skip Connections are Pure Magic:
When downsampling (pooling), the model loses fine spatial information (individual coral edges, grain, texture).
By passing **Skip Connections** directly from the encoder layers across to the decoder layers, the network combines:
1. **Deep Context** (understanding the ambient water color cast and depth)
2. **High-Resolution Detail** (preserving sharp boundaries and crisp texture without blurriness)""")

    code(r"""def conv_block(x, num_filters, name_prefix):
    '''
    A standard Convolutional Block consisting of:
    Conv2D -> BatchNormalization -> ReLU activation -> Conv2D -> BatchNormalization -> ReLU
    '''
    x = layers.Conv2D(num_filters, (3, 3), padding='same', name=f'{name_prefix}_conv1')(x)
    x = layers.BatchNormalization(name=f'{name_prefix}_bn1')(x)
    x = layers.Activation('relu', name=f'{name_prefix}_relu1')(x)
    
    x = layers.Conv2D(num_filters, (3, 3), padding='same', name=f'{name_prefix}_conv2')(x)
    x = layers.BatchNormalization(name=f'{name_prefix}_bn2')(x)
    x = layers.Activation('relu', name=f'{name_prefix}_relu2')(x)
    return x

def build_underwater_cnn(input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)):
    '''
    Constructs the complete Encoder-Decoder CNN with Skip Connections.
    '''
    inputs = layers.Input(shape=input_shape, name='raw_underwater_input')
    
    # ---------- ENCODER (Contracting Path) ----------
    # Level 1: 256 x 256
    e1 = conv_block(inputs, num_filters=32, name_prefix='enc1')
    p1 = layers.MaxPooling2D(pool_size=(2, 2), name='pool1')(e1)  # -> 128 x 128
    
    # Level 2: 128 x 128
    e2 = conv_block(p1, num_filters=64, name_prefix='enc2')
    p2 = layers.MaxPooling2D(pool_size=(2, 2), name='pool2')(e2)  # -> 64 x 64
    
    # ---------- BOTTLENECK (Deepest Features) ----------
    # Level 3: 64 x 64
    b = conv_block(p2, num_filters=128, name_prefix='bottleneck')
    
    # ---------- DECODER (Expanding Path with Skip Connections) ----------
    # Level 2 Upsample: 64 x 64 -> 128 x 128
    u2 = layers.UpSampling2D(size=(2, 2), name='upsample2')(b)
    # Concatenate with Skip Connection from e2
    concat2 = layers.Concatenate(name='skip_connection_2')([u2, e2])
    d2 = conv_block(concat2, num_filters=64, name_prefix='dec2')
    
    # Level 1 Upsample: 128 x 128 -> 256 x 256
    u1 = layers.UpSampling2D(size=(2, 2), name='upsample1')(d2)
    # Concatenate with Skip Connection from e1
    concat1 = layers.Concatenate(name='skip_connection_1')([u1, e1])
    d1 = conv_block(concat1, num_filters=32, name_prefix='dec1')
    
    # ---------- OUTPUT LAYER ----------
    # 1x1 Convolution maps 32 channels down to 3 RGB channels.
    # Sigmoid activation guarantees all output pixel intensities are strictly in [0.0, 1.0].
    outputs = layers.Conv2D(3, (1, 1), padding='same', activation='sigmoid', name='enhanced_output')(d1)
    
    model = models.Model(inputs=inputs, outputs=outputs, name='Underwater_Enhancement_CNN')
    return model

# Instantiate and inspect model
model = build_underwater_cnn()
model.summary()""")

    # ==========================================
    # STEP 7: LOSS FUNCTIONS & METRICS
    # ==========================================
    md(r"""---
## 📏 Step 7: Defining Loss Functions & Evaluation Metrics

### 1. Why not standard Mean Squared Error (MSE)?
Standard MSE calculates $(y_{\text{true}} - y_{\text{pred}})^2$. When pixels have small deviations, MSE squares them, making them tiny. As a result, neural networks trained with MSE often output **blurry, averaged results** because playing it safe minimizes squared error.

### 2. Our Combined Loss: L1 (MAE) + SSIM Loss
- **L1 Loss (Mean Absolute Error):** $|y_{\text{true}} - y_{\text{pred}}|$. Treats errors linearly, encouraging the network to preserve **sharp, high-frequency edges**.
- **SSIM (Structural Similarity Index):** Models how human vision perceives images by measuring:
  1. Luminance (brightness)
  2. Contrast
  3. Structural correlation
  SSIM ranges from $0$ (completely dissimilar) to $1.0$ (identical). We define SSIM loss as $(1.0 - \text{SSIM})$.

$$\mathcal{L}_{\text{total}} = 0.8 \times \mathcal{L}_{\text{L1}} + 0.2 \times (1.0 - \text{SSIM})$$

### 3. Quantitative Evaluation Metrics
- **PSNR (Peak Signal-to-Noise Ratio):** Measured in decibels (dB). Higher is better. A PSNR above 20 dB indicates good restoration; 25-30+ dB indicates excellent quality.
- **SSIM:** Measures structural fidelity. Higher is better (closer to 1.0).""")

    code(r"""def psnr_metric(y_true, y_pred):
    '''Calculates Peak Signal-to-Noise Ratio (in dB) between ground truth and prediction.'''
    return tf.image.psnr(y_true, y_pred, max_val=1.0)

def ssim_metric(y_true, y_pred):
    '''Calculates Structural Similarity Index Measure (SSIM) between ground truth and prediction.'''
    return tf.image.ssim(y_true, y_pred, max_val=1.0)

def combined_enhancement_loss(y_true, y_pred):
    '''
    Weighted combination of L1 (MAE) loss and Structural Similarity (SSIM) loss.
    L1 preserves edge sharpness, while SSIM ensures structural and perceptual realism.
    '''
    l1_loss = tf.reduce_mean(tf.abs(y_true - y_pred))
    ssim_val = tf.reduce_mean(tf.image.ssim(y_true, y_pred, max_val=1.0))
    ssim_loss = 1.0 - ssim_val
    return 0.8 * l1_loss + 0.2 * ssim_loss

# Compile model
optimizer = tf.keras.optimizers.Adam(learning_rate=2e-4)

model.compile(
    optimizer=optimizer,
    loss=combined_enhancement_loss,
    metrics=[psnr_metric, ssim_metric, 'mae']
)

print("✅ Model compiled successfully with Adam optimizer, Combined L1+SSIM loss, and PSNR/SSIM metrics!")""")

    # ==========================================
    # STEP 8: CALLBACKS & TRAINING
    # ==========================================
    md(r"""---
## 🏋️ Step 8: Training the Model with Visual Callbacks

### Smart Callbacks:
1. **ModelCheckpoint:** Automatically saves the best model weights whenever the validation loss improves.
2. **ReduceLROnPlateau:** If progress slows down, it automatically reduces the learning rate by $50\%$ to help the optimizer settle into the optimal minimum.
3. **EarlyStopping:** Halts training early if validation loss fails to improve for 6 consecutive epochs.
4. **VisualProgressCallback:** A custom callback that shows the network's live enhancement of a test image every few epochs right inside Colab!""")

    code(r"""from tensorflow.keras.callbacks import Callback, ModelCheckpoint, ReduceLROnPlateau, EarlyStopping

class VisualProgressCallback(Callback):
    '''
    Custom Keras callback that visualizes model enhancement progress on a 
    sample validation image at periodic epoch intervals.
    '''
    def __init__(self, sample_raw, sample_ref, frequency=5):
        super().__init__()
        self.sample_raw = sample_raw
        self.sample_ref = sample_ref
        self.frequency = frequency

    def on_epoch_end(self, epoch, logs=None):
        if (epoch + 1) % self.frequency == 0 or epoch == 0:
            pred = self.model.predict(tf.expand_dims(self.sample_raw, 0), verbose=0)[0]
            
            psnr_val = tf.image.psnr(self.sample_ref, pred, max_val=1.0).numpy()
            ssim_val = tf.image.ssim(self.sample_ref, pred, max_val=1.0).numpy()
            
            fig, axes = plt.subplots(1, 3, figsize=(12, 4))
            axes[0].imshow(self.sample_raw)
            axes[0].set_title("Input Raw Underwater", fontsize=10)
            axes[0].axis('off')
            
            axes[1].imshow(pred)
            axes[1].set_title(f"CNN Output (Epoch {epoch+1})\nPSNR: {psnr_val:.2f} dB | SSIM: {ssim_val:.3f}", fontsize=10, color="darkblue")
            axes[1].axis('off')
            
            axes[2].imshow(self.sample_ref)
            axes[2].set_title("Target Reference", fontsize=10)
            axes[2].axis('off')
            
            plt.suptitle(f"Epoch {epoch+1} Visual Progress Check", fontsize=12, fontweight="bold")
            plt.tight_layout()
            plt.show()

# Extract 1 validation sample for visual checking
for raw_sample_batch, ref_sample_batch in val_dataset.take(1):
    val_sample_raw = raw_sample_batch[0]
    val_sample_ref = ref_sample_batch[0]
    break

# Define training callbacks
checkpoint_cb = ModelCheckpoint(
    filepath="best_underwater_cnn.keras",
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)

reduce_lr_cb = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=3,
    min_lr=1e-6,
    verbose=1
)

early_stopping_cb = EarlyStopping(
    monitor="val_loss",
    patience=7,
    restore_best_weights=True,
    verbose=1
)

visual_cb = VisualProgressCallback(val_sample_raw, val_sample_ref, frequency=5)

callbacks_list = [checkpoint_cb, reduce_lr_cb, early_stopping_cb, visual_cb]
print("✅ Callbacks ready!")""")

    code(r"""# Train the model!
# In Google Colab with GPU, 20 epochs typically takes ~3 to 5 minutes.
EPOCHS = 20

print(f"🚀 Starting model training for {EPOCHS} epochs...")
history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS,
    callbacks=callbacks_list,
    verbose=1
)
print("🎉 Model training finished!")""")

    # ==========================================
    # STEP 9: TRAINING CURVES
    # ==========================================
    md(r"""---
## 📈 Step 9: Analyzing Training & Validation Curves

Plotting loss and metric curves over training epochs helps diagnose model behavior:
- **Loss Curve:** Should decrease smoothly.
- **PSNR & SSIM Curves:** Should increase as the model learns to restore colors and structures.
- **Overfitting Diagnosis:** If training loss continues dropping while validation loss rises, the model is overfitting. Thanks to our data augmentation and skip-connection architecture, training and validation curves should remain closely aligned!""")

    code(r"""def plot_training_history(history):
    epochs_range = range(1, len(history.history['loss']) + 1)
    
    plt.figure(figsize=(16, 5))
    
    # 1. Total Loss
    plt.subplot(1, 3, 1)
    plt.plot(epochs_range, history.history['loss'], 'b-o', label='Training Loss', markersize=4)
    plt.plot(epochs_range, history.history['val_loss'], 'r--s', label='Validation Loss', markersize=4)
    plt.title('Combined Loss (L1 + SSIM)', fontsize=12)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    
    # 2. PSNR Metric (Higher is better)
    plt.subplot(1, 3, 2)
    plt.plot(epochs_range, history.history['psnr_metric'], 'g-o', label='Train PSNR', markersize=4)
    plt.plot(epochs_range, history.history['val_psnr_metric'], 'm--s', label='Val PSNR', markersize=4)
    plt.title('PSNR (Peak Signal-to-Noise Ratio in dB)', fontsize=12)
    plt.xlabel('Epoch')
    plt.ylabel('dB')
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    
    # 3. SSIM Metric (Higher is better)
    plt.subplot(1, 3, 3)
    plt.plot(epochs_range, history.history['ssim_metric'], 'c-o', label='Train SSIM', markersize=4)
    plt.plot(epochs_range, history.history['val_ssim_metric'], 'y--s', label='Val SSIM', markersize=4)
    plt.title('SSIM (Structural Similarity)', fontsize=12)
    plt.xlabel('Epoch')
    plt.ylabel('Score (0-1)')
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    
    plt.tight_layout()
    plt.show()

plot_training_history(history)""")

    # ==========================================
    # STEP 10: TEST EVALUATION
    # ==========================================
    md(r"""---
## 🧪 Step 10: Quantitative & Qualitative Evaluation on Unseen Test Data

Now comes the ultimate test! We evaluate the trained model on our held-out **Test Set** (the 10% of images the model has never encountered before).""")

    code(r"""# Quantitative benchmark evaluation
test_results = model.evaluate(test_dataset, verbose=1)

print("\n" + "="*45)
print("🏆 TEST SET BENCHMARK PERFORMANCE:")
print(f"   • Test Combined Loss: {test_results[0]:.4f}")
print(f"   • Average Test PSNR:  {test_results[1]:.2f} dB")
print(f"   • Average Test SSIM:  {test_results[2]:.4f}")
print(f"   • Average Test MAE:   {test_results[3]:.4f}")
print("="*45)""")

    code(r"""def visualize_test_enhancements(model, test_dataset, num_samples=5):
    '''
    Generates a side-by-side gallery comparing:
    [1] Raw Underwater Input  |  [2] CNN Enhanced Output  |  [3] Ground-Truth Reference
    '''
    # Gather a batch from test set
    for raw_batch, ref_batch in test_dataset.take(1):
        preds = model.predict(raw_batch, verbose=0)
        
        num_to_show = min(num_samples, len(raw_batch))
        fig, axes = plt.subplots(num_to_show, 3, figsize=(14, 4 * num_to_show))
        if num_to_show == 1:
            axes = np.expand_dims(axes, 0)
            
        for i in range(num_to_show):
            raw = raw_batch[i].numpy()
            ref = ref_batch[i].numpy()
            pred = np.clip(preds[i], 0.0, 1.0)
            
            psnr_val = tf.image.psnr(ref, pred, max_val=1.0).numpy()
            ssim_val = tf.image.ssim(ref, pred, max_val=1.0).numpy()
            
            # 1. Raw Input
            axes[i, 0].imshow(raw)
            axes[i, 0].set_title(f"Test Sample #{i+1}: Raw Input", fontsize=11, color="navy")
            axes[i, 0].axis('off')
            
            # 2. CNN Enhanced
            axes[i, 1].imshow(pred)
            axes[i, 1].set_title(f"CNN Restored Output\nPSNR: {psnr_val:.2f} dB | SSIM: {ssim_val:.3f}", 
                                 fontsize=11, fontweight="bold", color="darkgreen")
            axes[i, 1].axis('off')
            
            # 3. Reference
            axes[i, 2].imshow(ref)
            axes[i, 2].set_title("Ground-Truth Reference", fontsize=11, color="purple")
            axes[i, 2].axis('off')
            
        plt.tight_layout()
        plt.show()
        break

visualize_test_enhancements(model, test_dataset, num_samples=4)""")

    # ==========================================
    # STEP 11: INFERENCE ON CUSTOM IMAGES
    # ==========================================
    md(r"""---
## 📸 Step 11: Interactive Inference on Any Custom Underwater Image!

You can now enhance any new underwater photograph you take or download from the internet!
Use the function below to pass the path to any custom image. In Google Colab, you can also run the file uploader widget!""")

    code(r"""def enhance_custom_image(image_path, model, output_path="enhanced_output.png"):
    '''
    Takes any arbitrary image path, resizes it, runs it through the trained CNN,
    displays the before/after comparison, and saves the enhanced image to disk.
    '''
    if not os.path.exists(image_path):
        print(f"❌ Error: Image '{image_path}' not found.")
        return None
        
    orig_pil = Image.open(image_path).convert('RGB')
    orig_w, orig_h = orig_pil.size
    
    # Preprocess
    img_tensor = tf.convert_to_tensor(orig_pil, dtype=tf.float32) / 255.0
    img_resized = tf.image.resize(img_tensor, [IMG_HEIGHT, IMG_WIDTH])
    img_batch = tf.expand_dims(img_resized, axis=0)
    
    # Predict with CNN
    enhanced_batch = model.predict(img_batch, verbose=0)
    enhanced_img = np.clip(enhanced_batch[0], 0.0, 1.0)
    
    # Resize back to original dimensions for saving
    enhanced_pil = Image.fromarray((enhanced_img * 255).astype(np.uint8))
    enhanced_pil_full = enhanced_pil.resize((orig_w, orig_h), Image.Resampling.LANCZOS)
    enhanced_pil_full.save(output_path)
    print(f"💾 Enhanced image successfully saved to: {output_path}")
    
    # Display comparison
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    axes[0].imshow(orig_pil)
    axes[0].set_title(f"Original Input Image ({orig_w}x{orig_h})", fontsize=12)
    axes[0].axis('off')
    
    axes[1].imshow(enhanced_pil_full)
    axes[1].set_title("CNN Enhanced Output", fontsize=12, fontweight="bold", color="darkgreen")
    axes[1].axis('off')
    
    plt.tight_layout()
    plt.show()
    return enhanced_pil_full

# Test on a sample from the test set:
sample_test_raw = test_pairs[0][0]
enhance_custom_image(sample_test_raw, model, output_path="sample_enhanced.png")""")

    code(r"""# 📥 To upload and enhance your own personal underwater photo in Google Colab:
# Uncomment the following block:

# from google.colab import files
# uploaded = files.upload()
# for uploaded_filename in uploaded.keys():
#     print(f"Processing uploaded photo: {uploaded_filename}")
#     enhance_custom_image(uploaded_filename, model, output_path=f"enhanced_{uploaded_filename}")""")

    # ==========================================
    # STEP 12: SAVE AND EXPORT
    # ==========================================
    md(r"""---
## 💾 Step 12: Saving & Exporting the Model

To use this model in a mobile app, web dashboard (like Streamlit), or production backend, save the entire architecture and trained weights.""")

    code(r"""# Save the model in Keras modern format
model.save("underwater_cnn_final.keras")
print("✅ Saved complete model to 'underwater_cnn_final.keras'")

# Demonstrate how to reload the model in future sessions:
custom_objects = {
    'combined_enhancement_loss': combined_enhancement_loss,
    'psnr_metric': psnr_metric,
    'ssim_metric': ssim_metric
}

reloaded_model = tf.keras.models.load_model("underwater_cnn_final.keras", custom_objects=custom_objects)
print("✅ Model successfully reloaded and verified!")""")

    # ==========================================
    # STEP 13: CONCLUSION & EXERCISES
    # ==========================================
    md(r"""---
## 🎓 Step 13: Summary, Key Takeaways & Beginner Experiments

### 🌟 Key Concepts Learned:
1. **Underwater Optical Degradation:** Why underwater images suffer from color loss (selective red absorption) and haze (particle scattering).
2. **Image-to-Image CNNs:** Unlike classifiers that output 1D labels, restoration networks output 3D image tensors of the same spatial dimension.
3. **U-Net & Skip Connections:** How skip connections prevent detail loss during downsampling by passing high-frequency spatial features directly from the encoder to the decoder.
4. **Perceptual Loss Design:** Why combining L1 loss (edge sharpness) with SSIM (structural fidelity) produces significantly cleaner restorations than standard MSE.
5. **Standard Quality Metrics:** How to evaluate computer vision models using PSNR (signal-to-noise ratio in dB) and SSIM (structural correlation).

---

### 🧪 Hands-On Experiments to Try Next:
- **Experiment 1 (Loss Tuning):** Change the loss weighting in `combined_enhancement_loss` (e.g. try $0.5 \times \text{L1} + 0.5 \times \text{SSIM}$) and see how it affects color saturation.
- **Experiment 2 (Resolution):** Change `IMG_HEIGHT` and `IMG_WIDTH` from $256$ to $384$ and observe how fine textures improve.
- **Experiment 3 (Deeper Network):** Add an additional encoder/decoder stage with 256 filters to see if capacity increases PSNR.
- **Experiment 4 (Color Space Conversion):** Convert images to the **CIE Lab** color space and train the CNN specifically to enhance the $a^*$ and $b^*$ chrominance channels!""")

    notebook_dict = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "provenance": [],
                "toc_visible": True
            },
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {
                    "name": "ipython",
                    "version": 3
                },
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.10.12"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 0
    }

    out_path = "Underwater_Image_Enhancement_CNN.ipynb"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(notebook_dict, f, indent=2)

    print(f"✨ Notebook successfully generated at: {os.path.abspath(out_path)}")
    print(f"   Total cells: {len(cells)}")

if __name__ == "__main__":
    create_notebook()
