import json
import os

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
import tensorflow as tf
from config import batch_size, data_generator, epochs, image_size
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Conv2D, Dense, Dropout, Flatten, Input, MaxPooling2D
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator

data_dir = os.path.join("model/img/")


train_datagen = data_generator


train_generator = train_datagen.flow_from_directory(
    data_dir,
    target_size=image_size,
    batch_size=batch_size,
    class_mode="categorical",
    shuffle=True,
)


model = Sequential(
    [
        Input(shape=(*image_size, 3)),  # Указываем форму входных данных здесь
        Conv2D(32, (3, 3), activation="relu"),
        MaxPooling2D(pool_size=(2, 2)),
        Conv2D(64, (3, 3), activation="relu"),
        MaxPooling2D(pool_size=(2, 2)),
        Conv2D(128, (3, 3), activation="relu"),
        MaxPooling2D(pool_size=(2, 2)),
        Flatten(),
        Dense(512, activation="relu"),
        Dropout(0.5),
        Dense(len(train_generator.class_indices), activation="softmax"),
    ]
)
# Компиляция модели
model.compile(optimizer=Adam(), loss="categorical_crossentropy", metrics=["accuracy"])

# Используем раннюю остановку, чтобы предотвратить переобучение
early_stopping = EarlyStopping(monitor="val_loss", patience=3)

# Обучение модели
history = model.fit(train_generator, epochs=epochs, callbacks=[early_stopping])

# Сохранение модели

# model.save("image_classifier.h5")
model.save("image_classifier.keras")

with open("categories.json", "w") as file:
    json.dump(train_generator.class_indices, file)
