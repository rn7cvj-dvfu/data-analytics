import os

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

from config import batch_size, data_generator, epochs, image_size
from PIL import Image
from sklearn.metrics import confusion_matrix
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

model = load_model("image_classifier.keras")

test_data_dir = os.path.join("model/img/")
test_datagen = data_generator

# Создание генератора для тестовых данных
test_generator = test_datagen.flow_from_directory(
    test_data_dir,
    target_size=image_size,  # Размер изображений, как в процессе обучения
    batch_size=batch_size,
    class_mode="categorical",  # Множественная классификация
    shuffle=False,  # Не перемешиваем, чтобы точно получить правильные метки
)

# Оценка модели на тестовых данных
loss, accuracy = model.evaluate(test_generator)
print(f"Test Loss: {loss}")
print(f"Test Accuracy: {accuracy}")



