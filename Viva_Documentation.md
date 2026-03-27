# Skin Detection Project: Complete Source Code Documentation for VIVA Preparation

This document provides a line-by-line and section-by-section explanation of the "Skin Detection" source code. It is designed to help you prepare for your VIVA by explaining the concepts, logic, and mathematics behind the code.

---

## 1. Import Statements

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt
```
*   **`cv2` (OpenCV)**: A library used for image processing tasks like reading images, converting color spaces, and applying basic operations.
*   **`numpy` (np)**: A fundamental package for scientific computing in Python. It is heavily used here for array operations, matrix mathematics (like covariance and inverse matrices), and masking.
*   **`matplotlib.pyplot` (plt)**: Used for data visualization, plotting graphs, and displaying the images and masks.

---

## 2. Data Collection (Loading Images)

```python
train_paths = ["train/img1.jpg", ..., "train/img20.jpg"]
train_images = []

for path in train_paths:
    img = cv2.imread(path)
    if img is not None:
        train_images.append(img)
```
*   **Concept**: We load a dataset of 20 training images and 5 testing images using `cv2.imread()`.
*   **VIVA Note**: `cv2.imread()` loads images in **BGR** (Blue, Green, Red) format by default, not RGB. This is why we later convert them to RGB for proper display using `matplotlib`.

---

## 3. Image Visualization

```python
for i, img in enumerate(train_images):
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    plt.subplot(4,5,i+1)
    plt.imshow(img_rgb)
    # ...
```
*   **`cv2.cvtColor(img, cv2.COLOR_BGR2RGB)`**: Converts the image from BGR (OpenCV format) to RGB (Standard format for displaying colors).
*   **`plt.subplot(4,5,i+1)`**: Creates a grid of 4 rows and 5 columns (total of 20 images) to plot the training dataset.

---

## 4. Chromaticity Color Space Conversion

```python
def rgb_to_chromaticity(img):
    img = img.astype(np.float32)

    R = img[:,:,2]  
    G = img[:,:,1]
    B = img[:,:,0]

    sumRGB = R + G + B + 1e-6

    r = R / sumRGB
    g = G / sumRGB

    return r, g
```
*   **Concept**: Chromaticity space (Normalized RGB) removes the intensity/brightness component from an image, making the skin detection algorithm **robust to changing lighting conditions**.
*   **Why `1e-6`?**: It is a very small number (0.000001) added to the denominator `sumRGB` to prevent **division by zero** in case a pixel is perfectly black (R=0, G=0, B=0).
*   **Variables**: 
    *   `img[:,:,2]` corresponds to the Red channel (since OpenCV is BGR: 0=Blue, 1=Green, 2=Red).
    *   `r` and `g` are the normalized chromaticity values. We don't need `b` because `b = 1 - r - g`.

---

## 5. Extracting Skin Pixels (Feature Extraction)

```python
for path in train_paths:
    # ...
    # Filter out near-black (non-skin) pixels
    mask = (R > 30) & (G > 30) & (B > 30)

    r, g = rgb_to_chromaticity(img)

    r_skin = r[mask]
    g_skin = g[mask]

    pixels = np.stack((r_skin, g_skin), axis=1)
    skin_pixels.append(pixels)
```
*   **Concept**: We are isolating the skin pixels from the training images to build a statistical model of what "skin" looks like.
*   **Thresholding / Masking (`R > 30`, `G > 30`, `B > 30`)**: Eliminates purely black backgrounds or very dark shadows that might skew our model.
*   **Output**: `skin_pixels` is a large 2D array containing the `(r, g)` pairs of all valid pixels across all training images.

---

## 6. Statistical Modeling (Mean and Covariance)

```python
mean = np.mean(skin_pixels, axis=0)
cov = np.cov(skin_pixels, rowvar=False)
inv_cov = np.linalg.inv(cov)
```
*   **`np.mean()`**: Calculates the center point (average `r` and average `g`) of all our skin pixels. This represents the "perfect" or "most typical" skin color.
*   **`np.cov()`**: Calculates the Covariance Matrix. This tells us how the `r` and `g` values vary together. It defines the shape of our skin color distribution (often an ellipse).
*   **`np.linalg.inv(cov)`**: Calculates the Inverse Covariance Matrix. This is required later for calculating the Mahalanobis distance.

---

## 7. Distance Metrics

### Mahalanobis Distance
```python
def mahalanobis_distance(pixel, mean, inv_cov):
    diff = pixel - mean
    left = diff.T @ inv_cov
    return np.sqrt( left @ diff)
```
*   **Concept**: A measure of distance between a point and a distribution. Unlike Euclidean distance, Mahalanobis distance **takes into account the variance and covariance (the shape of the distribution)**. 
*   **Formula**: `D = sqrt( (x - μ)^T * Σ^(-1) * (x - μ) )`
*   **Advantage**: It is highly effective for identifying whether an unknown pixel belongs to the skin color cluster. 

### Euclidean Distance
```python
def euclidean_distance(pixel, mean):
    diff = pixel - mean
    return np.sqrt(diff[0]**2 + diff[1]**2)
```
*   **Concept**: The straight-line distance between two points. It only looks at the absolute distance from the mean, completely ignoring the distribution's shape (the spread of actual skin colors).

---

## 8. Skin Detection in Test Images

```python
threshold_mah = 2.0
threshold_euc = 0.1

for img in test_images:
    r, g = rgb_to_chromaticity(img)
    # ... Initialize empty masks (arrays of zeros) ...

    for x in range(height):
        for y in range(width):
            pixel = np.array([r[x, y], g[x, y]])

            dist_mah = mahalanobis_distance(pixel, mean, inv_cov)
            dist_euc = euclidean_distance(pixel, mean)

            if dist_mah < threshold_mah:
                skin_mask_mah[x, y] = 255

            if dist_euc < threshold_euc:
                skin_mask_euc[x, y] = 255
```
*   **Concept**: For every pixel in our test images, we convert it to chromaticity and calculate its distance from our statistical "mean" skin color.
*   **Thresholding**: If the distance is less than our defined thresholds (`2.0` for Mahalanobis, `0.1` for Euclidean), we classify it as **Skin** and set the pixel value to `255` (White in our mask). If it's greater than the threshold, it remains `0` (Black).
*   **Result**: Two binary mask images showing where the algorithm believes skin is located. By analyzing the output, you will typically see that Mahalanobis provides a cleaner, more accurate mask than the Euclidean approach.

---
---

## 🎓 Potential VIVA Questions and Answers

**Q1: Why do we use the Chromaticity (Normalized RGB) color space instead of standard RGB?**
> Standard RGB is highly sensitive to changes in lighting (illumination). If a room is dark, the RGB values drop significantly. By normalizing (dividing by the sum of R+G+B), we remove the brightness (intensity) component. This leaves us with pure color information, making the algorithm robust to different lighting conditions.

**Q2: Why do we add `1e-6` when calculating `sumRGB`?**
> To avoid the "Divide by Zero" error. If an image has a perfectly black pixel `(R=0, G=0, B=0)`, the sum evaluates to 0. Adding `1e-6` acts as a fail-safe, resulting in a number very close to 0 but mathematically valid for division.

**Q3: What does the Covariance matrix represent in this context?**
> The Covariance matrix represents the shape, spread, and orientation of our skin color distribution in the 2D chromaticity space (r, g). It tells us how the 'r' and 'g' values vary concerning each other.

**Q4: Compare Mahalanobis Distance and Euclidean Distance.**
> Euclidean distance is simply the straight-line distance from a point to the mean; it assumes data is spherically distributed. Mahalanobis distance factors in the variance and covariance of the data (using the inverse covariance matrix). Because skin color data forms an elliptical cluster rather than a perfect circle, Mahalanobis is far more accurate for classification. 

**Q5: What happens if you increase or decrease the thresholds (`threshold_mah = 2.0`, `threshold_euc = 0.1`)?**
> *   **Increasing**: Increasing the threshold will classify *more* pixels as skin (higher True Positives). However, it also increases the risk of classifying background objects as skin (higher False Positives).
> *   **Decreasing**: Decreasing the threshold becomes stricter. It will only classify pixels very close to the mean as skin. This lowers False Positives but increases the risk of not detecting actual skin (higher False Negatives).

**Q6: Why are the images loaded using OpenCV in BGR format, but plotted in RGB format?**
> By design convention, OpenCV reads images in BGR format due to historical hardware manufacturer preferences. However, libraries like Matplotlib expect images in standard RGB. If we don't convert them using `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)`, the red and blue color channels will be swapped when displayed.
