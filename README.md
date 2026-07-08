# Multimodal ML — Housing Price Prediction Using Images + Tabular Data

## Objective
Predict residential house sale prices by combining two types of input:
- **House images** — exterior photographs processed through a CNN
- **Tabular data** — structured features like square footage, bedrooms, and bathrooms

The goal is to demonstrate multimodal machine learning, where visual and structured
data are fused together into a single predictive model.

---

## Dataset
**SoCal Housing Dataset**
- Source: Kaggle — [ted8080/house-prices-and-images-socal](https://www.kaggle.com/datasets/ted8080/house-prices-and-images-socal)
- 15,474 residential properties in Southern California
- Price range: $195,000 — $2,000,000
- Average price: $703,121
- Split: 12,379 training / 3,095 test

**Tabular features used:**

| Feature | Description |
|---------|-------------|
| sqft    | Interior square footage |
| bed     | Number of bedrooms |
| bath    | Number of bathrooms |
| n_citi  | Numeric city identifier |

**Image data:** One exterior photograph per property, stored as JPEGs matched
to rows via `image_id`.

---

## Methodology / Approach

### 1. Tabular Preprocessing
- Dropped `street` (unique per property, no learnable signal) and `citi`
  (replaced by numeric `n_citi`)
- Filled missing values with column median
- Applied `StandardScaler` to numeric features
- Target variable (`price`) normalised to units of $100k for training stability

### 2. Image Preprocessing
- Resized all images to 224×224 pixels (ResNet requirement)
- Normalised pixel values using ImageNet mean and standard deviation
- Converted to PyTorch tensors

### 3. Model Architecture — Multimodal Fusion

```
House Image ──→ ResNet18 (pretrained) ──→ 512 image features ──┐
                                                                 ├──→ Fusion layers ──→ Price
Tabular Data ──→ Linear(4→64) → ReLU → Linear(64→32) ──────────┘
                  32 tabular features
```

- **Image branch:** ResNet18 pretrained on ImageNet, final classification
  layer removed, outputs 512-dimensional feature vector. Last ResNet block
  unfrozen for fine-tuning on house images.
- **Tabular branch:** Two-layer neural network reducing 4 features to
  32-dimensional representation.
- **Fusion:** Concatenated features (544 total) passed through Linear(544→128)
  → ReLU → Dropout(0.3) → Linear(128→1)

### 4. Training
- Optimiser: Adam (lr=0.0005)
- Loss function: MSELoss
- Scheduler: ReduceLROnPlateau (patience=3, factor=0.5)
- Epochs: 40
- Batch size: 32

### 5. Evaluation
- Metrics: Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE)
- Predictions rescaled back to USD after evaluation

---

## Key Results

| Metric | Value     |
|--------|-----------|
| MAE    | $211,480  |
| RMSE   | $288,434  |

---

## Key Observations and Findings

**1. Square footage was the strongest predictor (correlation: 0.58)**
Larger properties commanded higher prices in a consistent, learnable pattern.
Bathrooms (0.48) and bedrooms (0.35) added supporting signal.

**2. n_citi contributed almost no signal (correlation: 0.05)**
City names were encoded as arbitrary integers with no ordinal meaning.
The model could not learn that one city is more expensive than another
from a randomly assigned number. One-hot encoding city names or using
median neighbourhood income would significantly improve location signal.

**3. Images added context but faced quality limitations**
Exterior real estate photos vary widely in angle, zoom, lighting, and
quality. ResNet18, pretrained on clean ImageNet images, struggled to
extract consistent visual features. Standardised interior images at fixed
angles would yield stronger signal.

**4. The model learned directional patterns but not precision**
MAE of $211,480 on an average price of $703,121 represents ~30% average
error. The architecture correctly learned that larger, higher-bathroom
properties cost more but could not precisely pinpoint prices due to
limited tabular features and noisy images.

**5. Training loss decreased consistently (11.4 → 6.8 over 40 epochs)**
indicating the model was genuinely learning rather than memorising,
but had not fully converged — suggesting further improvement is possible
with more epochs or richer features.

---

## What Would Improve Performance
- Replace `n_citi` with meaningful location features (neighbourhood income,
  school ratings, distance to city centre)
- Add property age, lot size, and condition rating as tabular features
- Use standardised interior images at consistent angles and lighting
- Unfreeze more ResNet layers for deeper fine-tuning
- Try a more powerful backbone (ResNet50, EfficientNet)

---

## Skills Demonstrated
- Multimodal machine learning (image + tabular fusion)
- Convolutional Neural Networks (CNNs) with transfer learning
- PyTorch Dataset and DataLoader pipeline
- Hyperparameter tuning and overfitting diagnosis
- Regression modelling and evaluation (MAE, RMSE)
