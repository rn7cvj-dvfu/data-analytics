from tensorflow.keras.preprocessing.image import ImageDataGenerator

image_size = (256, 256)
batch_size = 16
epochs = 64


data_generator = ImageDataGenerator(
    rescale=1.0 / 255.0,  # Нормализация изображений
    rotation_range=40,  # Случайные повороты
    width_shift_range=0.2,  # Сдвиг по горизонтали
    height_shift_range=0.2,  # Сдвиг по вертикали
    shear_range=0.2,  # Сдвиг по углу
    zoom_range=0.2,  # Масштабирование
    horizontal_flip=True,  # Отражение по горизонтали
    fill_mode="nearest",  # Заполнение пропусков после трансформации
    brightness_range=[0.8, 1.2],  # Изменение яркости
    channel_shift_range=50.0,  # Сдвиг интенсивности каналов (RGB)
)
