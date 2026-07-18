#Folder creation,JSON saving,JSON loading
#Used By Scrapers,Storage,Pipeline
import json
from pathlib import Path
from typing import Any


def ensure_directory(directory: Path) -> None:
    """
    Create directory if it does not exist.
    """

    directory.mkdir(parents=True,exist_ok=True)


def save_json(data: Any,file_path: Path) -> None:
    """
    Save data as JSON.
    """

    ensure_directory(file_path.parent)

    with open(file_path,"w",encoding="utf-8") as json_file:

        json.dump(data,json_file,indent=4,ensure_ascii=False)


def load_json(file_path: Path) -> Any:
    """
    Load JSON data.
    """

    with open(file_path,"r",encoding="utf-8") as json_file:

        return json.load(json_file)