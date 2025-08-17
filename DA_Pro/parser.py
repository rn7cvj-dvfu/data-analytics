import requests

url = "https://www.farpost.ru/mmy.txt?action=viewdir_local_delivery_items_show&_=1734582827766&keyName=1"

headers = {
    "Accept": "*/*",
    "Accept-Language": "ru-RU,ru;q=0.9",
    "Priority": "u=1, i",
    "Sec-Fetch-Dest": "empty",
    "Sec-Fetch-Mode": "cors",
    "Sec-Fetch-Site": "same-origin",
    "X-Requested-With": "XMLHttpRequest",
}

referrer = "https://www.farpost.ru/vladivostok/home/materials/ceiling/+/%D0%9E%D0%B1%D0%BE%D0%B8/?wallpaperPicture%5B%5D=arhitektura"
headers["Referer"] = referrer

response = requests.get(
    url,
    headers=headers,
    cookies={"_your_session_cookie_here": "value"},
    allow_redirects=True,
)

if response.status_code == 200:
    print(response.raw)
    # print(response.json())
    print(response.content)
    print(response.text)
else:
    print(f"Request failed with status code {response.status_code}")
