import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from keras.utils import to_categorical
from keras import layers, Sequential
from keras.models import load_model


# LOAD MNIST CSV DATA

def load_mnist_csv(path):
    df = pd.read_csv(path, header=None)
    labels = df.iloc[:, 0].values                     
    images = df.iloc[:, 1:].values.astype("float32")  
    images = images.reshape(-1, 28, 28, 1) / 255.0     
    return images, labels



# CNN MODEL

def build_mnist_cnn():
    model = Sequential([
        layers.Conv2D(32, (3, 3), activation="relu", input_shape=(28, 28, 1)),
        layers.MaxPooling2D(),

        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D(),

        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dense(10, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

# MAIN TRAINING

if __name__ == "__main__":
    print("Training MNIST CNN...\n")

    # Load datasets
    x_train, y_train = load_mnist_csv("mnist_train.csv")
    x_test,  y_test  = load_mnist_csv("mnist_test.csv")

    # One-hot encode labels
    y_train = to_categorical(y_train, 10)
    y_test  = to_categorical(y_test, 10)

    # Build model
    model = build_mnist_cnn()

    # Train
    history = model.fit(
        x_train, y_train,
        validation_data=(x_test, y_test),
        epochs=5,
        batch_size=32,
        verbose=1
    )

    # Evaluate
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"\nFinal Test Accuracy: {test_acc * 100:.2f}%")

    # Save model
    model.save("saved_mnist_model.h5")
    print("Model saved as saved_mnist_model.h5")

    # Plot graph
    plt.figure(figsize=(10, 5))
    plt.plot(history.history["accuracy"], label="Training Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
    plt.title("Q2 CNN Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.savefig("Q2_CNN_res.png")
    plt.show()
