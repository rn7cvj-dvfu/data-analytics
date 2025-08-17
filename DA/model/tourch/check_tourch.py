import torch


def check():

    try:
        x = torch.rand(5, 3)
        return "Pytorch installed"
    except Exception as e:
        return str(e)


if __name__ == "__main__":
    print("Доступен ли GPU:", torch.cuda.is_available())
    print("Имя устройства:", torch.cuda.get_device_name(0))
