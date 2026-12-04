import io
import os
import random
import sys
import time
import urllib.request
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd
from PIL import Image
from skimage.feature import hog
from skimage.filters import sobel
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
import joblib
import requests
from io import BytesIO
from sketch import sketch_animal
import numpy as np

df = pd.read_parquet("train-00000-of-00001.parquet")

ALL_NAMES = ["Butterfly", "Cat", "Chicken", "Cow", "Dog",
             "Elephant", "Horse", "Sheep", "Spider", "Squirrel"]
KEEP = ["Butterfly", "Cat", "Dog"]

def load_images(parquet_path):
    """Yield (image, label) for the kept animals in the parquet file."""
    df = pd.read_parquet(parquet_path)
    df["name"] = df["label"].map(dict(enumerate(ALL_NAMES)))
    df = df[df["name"].isin(KEEP)]

    for cell, name in zip(df["image"], df["name"]):
        try:
            img = Image.open(io.BytesIO(cell["bytes"])).convert("RGB")
        except Exception:
            continue          # skip anything unreadable
        yield img, name

def colour_histogram(img, bins=(8, 4, 4)):
    """Return the fraction of pixels in each hue/saturation/brightness bucket."""
    img = img.resize((128, 128))
    hsv = np.asarray(img.convert("HSV"), dtype=float).reshape(-1, 3)
    hist, _ = np.histogramdd(hsv, bins=bins, range=((0, 256),) * 3)
    hist = hist.flatten()
    return hist / hist.sum()

# try it on the first image
img, label = next(load_images("train-00000-of-00001.parquet"))
h = colour_histogram(img)

from skimage.feature import hog

def hog_features(img):
    """Return edge-direction features for a greyscale version of the image."""
    gray = np.asarray(img.convert("L").resize((128, 128)), dtype=float) / 255.0
    return hog(gray, orientations=9, pixels_per_cell=(16, 16),
               cells_per_block=(2, 2))

# try it on the first image
img, label = next(load_images("train-00000-of-00001.parquet"))
f = hog_features(img)

from skimage.filters import sobel

def shape_features(img):
    """Return 7 numbers describing the outline found from strong edges."""
    gray = np.asarray(img.convert("L").resize((128, 128)), dtype=float) / 255.0
    edges = sobel(gray)                          # edge strength at every pixel
    mask = edges > (edges.mean() + edges.std())  # keep only the strong edges
    ys, xs = np.nonzero(mask)
    if len(xs) < 10:                             # almost no edges found
        return np.zeros(7)
    x0, x1 = np.percentile(xs, [2, 98])          # outline box, ignoring stray pixels
    y0, y1 = np.percentile(ys, [2, 98])
    w, h = max(x1 - x0, 1), max(y1 - y0, 1)
    return np.array([
        w / h,                       # width vs height
        w / 128,                     # width as a share of the image
        h / 128,                     # height as a share of the image
        mask.sum() / (w * h),        # how filled the box is with edges
        mask.mean(),                 # overall edge density
        (xs.mean() - x0) / w,        # where the edges sit, left to right
        (ys.mean() - y0) / h,        # where the edges sit, top to bottom
    ])

# try it on the first image
img, label = next(load_images("train-00000-of-00001.parquet"))
s = shape_features(img)

def extract_features(img):
    """Return the three feature arrays for one image."""
    img = img.convert("RGB")
    colour = colour_histogram(img)    # 128 values
    edges = hog_features(img)         # 1,764 values
    shape = shape_features(img)       # 7 values
    return colour, edges, shape

# try it on the first image


def build_dataset(parquet_path, out_path="features.npz"):
    colour_rows, hog_rows, shape_rows, labels = [], [], [], []
    skipped = 0

    for i, (img, label) in enumerate(load_images(parquet_path)):
        try:
            colour, edges, shape = extract_features(img)
        except Exception:
            skipped += 1
            continue
        colour_rows.append(colour)
        hog_rows.append(edges)
        shape_rows.append(shape)
        # labels become 0 / 1 / 2 (Butterfly / Cat / Dog)
        labels.append(KEEP.index(label) if isinstance(label, str) else label)

        if i % 500 == 0:
            print(f"processed {i}")

    np.savez(out_path,
             colour=np.array(colour_rows),
             hog=np.array(hog_rows),
             shape=np.array(shape_rows),
             y=np.array(labels))

if not os.path.exists("features.npz"):
    build_dataset("train-00000-of-00001.parquet")

data = np.load("features.npz")

y = data["y"]
idx = np.arange(len(y))
def centre_crop(img, frac=0.6):
    """Keep the middle `frac` of the width and height."""
    w, h = img.size
    cw, ch = int(w * frac), int(h * frac)
    left, top = (w - cw) // 2, (h - ch) // 2
    return img.crop((left, top, left + cw, top + ch))

def extract_crop_features(img):
    """Same three features, measured on the centre crop only."""
    crop = centre_crop(img.convert("RGB"))
    return colour_histogram(crop), hog_features(crop), shape_features(crop)

def build_crop_dataset(parquet_path, out_path="crop_features.npz"):
    colour_rows, hog_rows, shape_rows, labels = [], [], [], []
    for i, (img, label) in enumerate(load_images(parquet_path)):
        colour, edges, shape = extract_crop_features(img)
        colour_rows.append(colour)
        hog_rows.append(edges)
        shape_rows.append(shape)
        labels.append(KEEP.index(label) if isinstance(label, str) else label)
        if i % 500 == 0:
            print(f"processed {i}")
    np.savez(out_path,
             colour=np.array(colour_rows),
             hog=np.array(hog_rows),
             shape=np.array(shape_rows),
             y=np.array(labels))


if not os.path.exists("crop_features.npz"):
    build_crop_dataset("train-00000-of-00001.parquet")


crop = np.load("crop_features.npz")
assert np.array_equal(data["y"], crop["y"])

y = data["y"]
X = np.concatenate([data["colour"], data["hog"], data["shape"],
                    crop["colour"], crop["hog"], crop["shape"]], axis=1)
# (7613, 3798)

train_idx, rest_idx = train_test_split(
    idx, test_size=0.30, stratify=y, random_state=42)
val_idx, test_idx = train_test_split(
    rest_idx, test_size=0.50, stratify=y[rest_idx], random_state=42)
# 5329 1142 1142

scaler = StandardScaler().fit(X[train_idx])
Xtr = scaler.transform(X[train_idx])
Xval = scaler.transform(X[val_idx])

model = SVC(class_weight="balanced").fit(Xtr, y[train_idx])

joblib.dump((scaler, model), "animal_model.joblib")

import requests
from io import BytesIO

def predict_image_from_url(img_url, scaler, model, classes=KEEP):
    response = requests.get(img_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
    response.raise_for_status()                      # raises an error if the download failed

    img = Image.open(BytesIO(response.content)).convert("RGB")
    features = np.concatenate([*extract_features(img),           # colour, HOG, shape
                               *extract_crop_features(img)])     # same three, centre crop
    x = scaler.transform(features.reshape(1, -1))

    pred = int(model.predict(x)[0])
    return classes[pred]


print("Try predicting!")

while True:
    url = input("Image URL (q to quit): ").strip()
    if url == "q":
        break
    try:
        animal = predict_image_from_url(url, scaler, model)
        sketch_animal(animal)
    except Exception as e:
        print("try again:", e)