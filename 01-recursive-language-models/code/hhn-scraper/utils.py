import os
import re

def clean_filename(name):
    name = re.sub(r'[\\/*?:"<>|]', "", name)
    return name.strip().replace(" ", "_")


def create_folder(path):
    if not os.path.exists(path):
        os.makedirs(path)
