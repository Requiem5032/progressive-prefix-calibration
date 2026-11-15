import os


def create_dir(dir_path):
    os.makedirs(dir_path, exist_ok=True)
