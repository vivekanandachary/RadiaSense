# RadiaSense - X-ray normal vs abnormal classifier
# Run with: python train.py
#
# If there is a "data" folder with one sub-folder per class
# (for example data/normal and data/abnormal) it uses those images.
# If not, it makes simple fake X-ray images so everything still runs.

import os
import numpy as np
import joblib
from PIL import Image

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, recall_score, precision_score, confusion_matrix

SIZE = 64            # every image is resized to 64 x 64
PATCH = 12           # size of the grey square used for the heatmap
STEP = 6


def load_image(img):
    """Takes a PIL image, returns a 64x64 array with values from 0 to 1."""
    img = img.convert("L").resize((SIZE, SIZE))
    return np.asarray(img, dtype=np.float32) / 255.0


def load_folder(folder="data"):
    classes = sorted(d for d in os.listdir(folder) if os.path.isdir(os.path.join(folder, d)))
    if len(classes) != 2:
        raise ValueError("data folder needs exactly 2 class folders, found: " + str(classes))

    # the folder with "normal" in its name is class 0
    if "normal" in classes[1].lower():
        classes = [classes[1], classes[0]]

    images, labels = [], []
    for label, name in enumerate(classes):
        path = os.path.join(folder, name)
        for file in os.listdir(path):
            if file.lower().endswith((".jpg", ".jpeg", ".png")):
                images.append(load_image(Image.open(os.path.join(path, file))))
                labels.append(label)
    return np.array(images), np.array(labels), classes


def fake_xray(abnormal, rng):
    """A rough drawing of a chest: two dark lungs, a bright spine.
    Abnormal ones get a bright cloudy patch inside one lung.
    Every image is a bit different so the task is not too easy."""
    y, x = np.mgrid[0:SIZE, 0:SIZE] / SIZE
    img = rng.uniform(0.45, 0.65) + 0.1 * (y - 0.5)

    for cx in (0.3, 0.7):  # left and right lung
        w = rng.uniform(0.14, 0.2)
        h = rng.uniform(0.25, 0.33)
        lung = ((x - cx) / w) ** 2 + ((y - 0.5) / h) ** 2 < 1
        img[lung] -= rng.uniform(0.2, 0.35)

    img[:, 29:35] += 0.15  # spine

    # harmless bright spots in some normal images too (like ribs or vessels)
    for _ in range(rng.integers(0, 3)):
        px, py = rng.uniform(0.15, 0.85), rng.uniform(0.3, 0.7)
        img += rng.uniform(0.03, 0.1) * np.exp(-((x - px) ** 2 + (y - py) ** 2) / 0.003)

    if abnormal:
        cx = rng.choice([0.3, 0.7]) + rng.uniform(-0.06, 0.06)
        cy = rng.uniform(0.4, 0.6)
        strength = rng.uniform(0.06, 0.25)
        img += strength * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / 0.008)

    img += rng.normal(0, 0.06, img.shape)  # noise
    return np.clip(img, 0, 1).astype(np.float32)


def make_fake_data(n=3000):
    rng = np.random.default_rng(3)
    labels = rng.integers(0, 2, n)
    images = np.array([fake_xray(l == 1, rng) for l in labels])
    return images, labels, ["normal", "abnormal"]


def get_data():
    if os.path.isdir("data"):
        print("Using images from the data folder")
        return load_folder("data") + (False,)
    print("No data folder found, using fake images")
    return make_fake_data() + (True,)


def train_model():
    images, labels, classes, fake = get_data()
    X = images.reshape(len(images), -1)   # flatten each image into one row

    X_train, X_rest, y_train, y_rest = train_test_split(
        X, labels, test_size=0.3, random_state=1, stratify=labels)
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.5, random_state=1, stratify=y_rest)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=500, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=150, class_weight="balanced",
                                                random_state=1, n_jobs=-1),
    }

    best_name, best_model, best_recall = None, None, -1
    for name, model in models.items():
        model.fit(X_train, y_train)
        # recall on the abnormal class matters most, missing one is worse
        recall = recall_score(y_val, model.predict(X_val))
        print(name, "- validation recall:", round(recall, 3))
        if recall > best_recall:
            best_name, best_model, best_recall = name, model, recall

    pred = best_model.predict(X_test)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    results = {
        "accuracy": accuracy_score(y_test, pred),
        "recall": recall_score(y_test, pred),
        "precision": precision_score(y_test, pred),
        "missed": int(fn),
        "false_alarms": int(fp),
        "test_images": len(y_test),
    }

    # the average training image, used by the heatmap
    average = X_train.mean(axis=0).reshape(SIZE, SIZE)

    return {"name": best_name, "model": best_model, "results": results,
            "classes": classes, "fake_data": fake, "average": average}


def predict(data, img_array):
    """Returns the probability that the image is abnormal."""
    return float(data["model"].predict_proba(img_array.reshape(1, -1))[0, 1])


def make_heatmap(data, img_array):
    """Replaces one square at a time with the average image and checks how
    much the abnormal probability drops. Big drop = that area pushed the
    result towards abnormal. (This is an occlusion map, not Grad-CAM.)"""
    base = predict(data, img_array)

    versions, positions = [], []
    for r in range(0, SIZE - PATCH + 1, STEP):
        for c in range(0, SIZE - PATCH + 1, STEP):
            temp = img_array.copy()
            temp[r:r + PATCH, c:c + PATCH] = data["average"][r:r + PATCH, c:c + PATCH]
            versions.append(temp.reshape(-1))
            positions.append((r, c))

    probs = data["model"].predict_proba(np.array(versions))[:, 1]

    heat = np.zeros((SIZE, SIZE))
    count = np.zeros((SIZE, SIZE))
    for (r, c), p in zip(positions, probs):
        heat[r:r + PATCH, c:c + PATCH] += base - p
        count[r:r + PATCH, c:c + PATCH] += 1

    heat = np.clip(heat / np.maximum(count, 1), 0, None)
    if heat.max() > 0:
        heat = heat / heat.max()
    return heat


def overlay(img_array, heat, size=320):
    """Puts the heatmap in red on top of the image. Returns a PIL image."""
    gray = Image.fromarray((img_array * 255).astype(np.uint8)).resize((size, size))
    heat_big = np.asarray(Image.fromarray((heat * 255).astype(np.uint8)).resize((size, size)),
                          dtype=np.float32) / 255
    rgb = np.stack([np.asarray(gray, dtype=np.float32)] * 3, axis=-1)
    rgb[..., 0] = rgb[..., 0] * (1 - 0.6 * heat_big) + 255 * 0.6 * heat_big
    rgb[..., 1] *= 1 - 0.6 * heat_big
    rgb[..., 2] *= 1 - 0.6 * heat_big
    return Image.fromarray(rgb.astype(np.uint8))


if __name__ == "__main__":
    data = train_model()
    r = data["results"]
    print("\nBest model:", data["name"])
    print("Accuracy:", round(r["accuracy"] * 100, 2), "%")
    print("Recall (abnormal found):", round(r["recall"] * 100, 2), "%")
    print("Precision:", round(r["precision"] * 100, 2), "%")
    print("Missed abnormal:", r["missed"], "| False alarms:", r["false_alarms"],
          "| out of", r["test_images"])
    joblib.dump(data, "model.joblib")
    print("Model saved")
