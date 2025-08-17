import os

import requests

# Ваш токен для доступа к Hugging Face API
HUGGINGFACE_TOKEN = "HUGGINGFACE_TOKEN "

# Список категорий и их количество изображений
categories = {
    "города": 1,
    "графика": 1,
    "другое": 1,
    "кирпич": 1,
    "космос": 1,
    "мультики": 1,
    "однотонные": 1,
    "орнаменты": 1,
    "птицы": 1,
    "растения": 1,
    "цветы": 1,
    "штукатура и бетон": 1,
}


# Генерация изображений для каждой категории
def generate_images(category, num_images):
    # Подключаемся к Hugging Face API с токеном
    headers = {
        "Authorization": f"Bearer {HUGGINGFACE_TOKEN}",
    }

    # Генерация изображений на основе текстового запроса
    for i in range(num_images):
        prompt = f"wall decor for {category}"  # Текстовый запрос для генерации
        data = {
            "inputs": prompt,
            "options": {"wait_for_model": True},
            "parameters": {
                "width": 256,  # Ширина изображения
                "height": 256,  # Высота изображения
            },
        }

        # Отправляем запрос к модели
        response = requests.post(
            "https://api-inference.huggingface.co/models/stabilityai/stable-diffusion-2",
            headers=headers,
            json=data,
        )

        if response.status_code == 200:
            # Скачиваем изображение
            image_url = response.json()["url"]
            img_data = requests.get(image_url).content
            filename = f"{category}_{i+1}.png"

            # Сохраняем изображение
            with open(filename, "wb") as img_file:
                img_file.write(img_data)
            print(f"Image {i+1} for {category} saved as {filename}")
        else:
            print(f"Error generating image for {category}: {response.text}")


# Основная функция для генерации всех изображений по категориям
def generate_all_images():
    for category, num_images in categories.items():
        print(f"Generating {num_images} images for category: {category}")
        generate_images(category, num_images)


# Запускаем процесс генерации
if __name__ == "__main__":
    generate_all_images()
