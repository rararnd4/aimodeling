import numpy as np
from PIL import Image, ImageOps
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


def read_gray(path):
    with Image.open(path) as image:
        gray = ImageOps.exif_transpose(image).convert("L")
        gray = ImageOps.fit(gray, (64, 64), method=Image.Resampling.BILINEAR)
        return np.asarray(gray, dtype=np.float32) / 255


def grid_means(values):
    return values.reshape(8, 8, 8, 8).mean(axis=(1, 3)).ravel()


def extract_features(paths):
    rows = []
    for path in paths:
        gray = read_gray(path)
        horizontal = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
        vertical = np.abs(np.diff(gray, axis=0, prepend=gray[:1]))
        rows.append(np.concatenate([grid_means(gray), grid_means(horizontal), grid_means(vertical)]))
    return np.asarray(rows)


def make_preprocessor():
    return make_pipeline(FunctionTransformer(extract_features), StandardScaler())
