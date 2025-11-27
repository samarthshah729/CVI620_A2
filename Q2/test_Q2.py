import numpy as np
import pandas as pd
from keras.models import load_model

# Load trained model
model = load_model("saved_mnist_model.h5")

# Load MNIST test csv
test_csv = pd.read_csv("mnist_test.csv", header=None)

# First column = label
y_true = test_csv.iloc[:, 0].values

# Remaining 784 columns = image pixels
x_test = test_csv.iloc[:, 1:].values.astype("float32")

# Normalize and reshape to (28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1) / 255.0


def predict_single(index):
    img = x_test[index:index+1]   # shape (1,28,28,1)
    pred = model.predict(img, verbose=0)
    digit = np.argmax(pred)
    conf = float(np.max(pred) * 100)
    return digit, conf


# Evaluate all images
correct = 0

print("\n=== Testing MNIST Test Set ===")

for i in range(len(x_test)):
    pred_digit, conf = predict_single(i)
    true_digit = y_true[i]
    print(f"Image {i}: Predicted = {pred_digit} ({conf:.2f}%), True = {true_digit}")

    if pred_digit == true_digit:
        correct += 1

accuracy = correct / len(x_test) * 100

print("\n==============================")
print(f"Total Accuracy: {accuracy:.2f}%")
print("==============================")
