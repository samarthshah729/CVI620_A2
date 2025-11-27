import numpy as np
import cv2
import glob
from keras.models import load_model
import os

IMG_SIZE = 150

# Load saved CNN model
model = load_model("saved_cnn_model.h5")

def preprocess(path):
    img = cv2.imread(path)
    if img is None:
        print("  Could not load:", path)
        return None

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    return img

def predict(path):
    img = preprocess(path)
    if img is None:
        return None, None

    pred = model.predict(img, verbose=0)
    idx = np.argmax(pred)
    label = "Cat" if idx == 0 else "Dog"
    confidence = float(np.max(pred) * 100)
    return label, confidence

def test_folder(folder, true_label):
    files = glob.glob(folder + "/*")
    correct = 0

    print(f"\n=== Testing folder: {folder} ===")
    for f in files:
        label, conf = predict(f)
        print(f"{os.path.basename(f)} → {label} ({conf:.2f}%)")

        # Calculate accuracy
        if label == true_label:
            correct += 1

    acc = (correct / len(files)) * 100
    print(f"\nAccuracy for {true_label}: {acc:.2f}%")
    return correct, len(files)


if __name__ == "__main__":
    cat_correct, cat_total = test_folder("./test/Cat", "Cat")
    dog_correct, dog_total = test_folder("./test/Dog", "Dog")

    total_correct = cat_correct + dog_correct
    total = cat_total + dog_total

    print("\n==============================")
    print(f"Overall Accuracy: {(total_correct/total)*100:.2f}%")
    print("==============================")
