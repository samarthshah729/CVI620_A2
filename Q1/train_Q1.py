import numpy as np
import matplotlib.pyplot as plt
import glob
import cv2
import os
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
from keras.utils import to_categorical
from keras import layers, Sequential
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from keras.models import save_model

IMG_SIZE = 150

TRAIN_CAT = "./train/Cat/*"
TRAIN_DOG = "./train/Dog/*"
TEST_CAT  = "./test/Cat/*"
TEST_DOG  = "./test/Dog/*"


# ------ LOAD IMAGES --------
def load_images(pattern, flatten=True):
    images, labels = [], []

    for file in glob.glob(pattern):
        img = cv2.imread(file)
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = img / 255.0
        if flatten:
            img = img.flatten()

        images.append(img)
        label = "cat" if "cat" in os.path.basename(file).lower() else "dog"
        labels.append(label)

    return np.array(images), np.array(labels)


# -------- LOAD DATASET ------
def load_dataset(flatten=True):
    train_cat_x, train_cat_y = load_images(TRAIN_CAT, flatten)
    train_dog_x, train_dog_y = load_images(TRAIN_DOG, flatten)
    test_cat_x,  test_cat_y  = load_images(TEST_CAT,  flatten)
    test_dog_x,  test_dog_y  = load_images(TEST_DOG,  flatten)

    x_train = np.concatenate([train_cat_x, train_dog_x])
    x_test  = np.concatenate([test_cat_x, test_dog_x])

    y_train = np.concatenate([train_cat_y, train_dog_y])
    y_test  = np.concatenate([test_cat_y, test_dog_y])

    idx = np.random.permutation(len(x_train))
    return x_train[idx], x_test, y_train[idx], y_test


# ------ CNN MODEL
def build_cnn():
    model = Sequential([
        layers.Conv2D(32, (3,3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
        layers.MaxPooling2D(),
        layers.Dropout(0.1),

        layers.Conv2D(64, (3,3), activation='relu'),
        layers.MaxPooling2D(),
        layers.Dropout(0.1),

        layers.Conv2D(128, (3,3), activation='relu'),
        layers.MaxPooling2D(),
        layers.Dropout(0.2),

        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(2, activation='softmax')
    ])

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model


# -------- TRAIN CNN 
def train_cnn():
    x_train, x_test, y_train, y_test = load_dataset(flatten=False)

    le = LabelEncoder()
    y_train = to_categorical(le.fit_transform(y_train), 2)
    y_test  = to_categorical(le.transform(y_test), 2)

    augment = ImageDataGenerator(
        rotation_range=10,
        horizontal_flip=True,
        width_shift_range=0.08,
        height_shift_range=0.08,
    )

    model = build_cnn()

    history = model.fit(
        augment.flow(x_train, y_train, batch_size=16),
        validation_data=(x_test, y_test),
        epochs=20,
        verbose=1
    )

    # Save graph
    plt.figure(figsize=(10,5))
    plt.plot(history.history['accuracy'], label="Train")
    plt.plot(history.history['val_accuracy'], label="Validation")
    plt.legend()
    plt.title("Improved CNN Accuracy")
    plt.savefig("Q1_CNN_res.png")
    plt.show()

    # SAVE MODEL HERE
    save_model(model, "saved_cnn_model.h5")
    print("\nModel saved as saved_cnn_model.h5")

    print(f"\nFinal Validation Accuracy: {history.history['val_accuracy'][-1] * 100:.2f}%")

    return model


if __name__ == "__main__":
    print("Training CNN model...\n")
    train_cnn()
