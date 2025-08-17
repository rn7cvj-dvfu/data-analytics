import os
import sys

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
import tensorflow as tf
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QFileDialog,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
from tensorflow.keras.preprocessing import image

# Загрузка обученной модели (из файла .keras или .h5)
model = tf.keras.models.load_model("image_classifier.keras")


# Класс для основного окна приложения
class ImageClassifierApp(QWidget):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Image Classifier")
        self.setGeometry(100, 100, 600, 400)

        self.layout = QVBoxLayout()

        self.btn_select_image = QPushButton("Выбрать фото", self)
        self.btn_select_image.clicked.connect(self.select_image)
        self.layout.addWidget(self.btn_select_image)

        self.image_label = QLabel(self)
        self.layout.addWidget(self.image_label)

        self.result_label = QLabel("Предсказанная категория: ", self)
        self.layout.addWidget(self.result_label)

        self.setLayout(self.layout)

    def select_image(self):

        file_path, _ = QFileDialog.getOpenFileName(
            self, "Выбрать изображение", "", "Image Files (*.png *.jpg *.bmp)"
        )

        if file_path:
            pixmap = QPixmap(file_path)
            self.image_label.setPixmap(pixmap.scaled(224, 224))  #
            self.predict_image(file_path)

    def predict_image(self, img_path):
        img = image.load_img(img_path, target_size=(224, 224))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)  # Добавляем размерность для батча
        img_array /= 255.0  # Нормализация

        # Получение предсказания
        prediction = model.predict(img_array)
        # predicted_class = np.argmax(prediction, axis=1)[
        #     0
        # ]  # Получаем индекс класса с максимальной вероятностью

        # Вывод предсказания
        self.result_label.setText(f"Предсказанная категория: {prediction}")


# Запуск приложения
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = ImageClassifierApp()
    window.show()
    sys.exit(app.exec_())
