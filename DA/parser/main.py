import os

import requests
from bs4 import BeautifulSoup
from tqdm import tqdm


def parse(src_directory: str, img_directory: str) -> None:

    def extract_image_sources(html_file: str) -> list[str]:

        srcs = []
        with open(html_file, "r", encoding="utf-8") as file:
            soup = BeautifulSoup(file, "html.parser")
            images = soup.find_all("img")
            srcs = [img.get("src") for img in images]

        return srcs

    def download_image(img_url: str, save_directory: str) -> bool:

        if not os.path.exists(save_directory):
            os.makedirs(save_directory)

        img_name = os.path.basename(img_url)
        img_path = os.path.join(save_directory, img_name) + ".jpg"

        response = requests.get(img_url)

        if response.status_code != 200:
            return False

        with open(img_path, "wb") as img_file:
            img_file.write(response.content)

        return True

    full_directory = os.path.abspath(src_directory)

    files = os.listdir(os.path.abspath(full_directory))

    for file in tqdm(files, desc="Processing files"):

        if not file.endswith(".html"):
            continue

        name = file.split(".")[0]
        srcs = extract_image_sources(full_directory + "/" + file)

        for src in tqdm(srcs, desc=f"Downloading images from {file}", leave=False):
            download_image(src, os.path.join(img_directory, name))


if __name__ == "__main__":

    parse("./parser/html-blocs/", "./parser/img/")
