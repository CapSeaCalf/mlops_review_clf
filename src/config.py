from pathlib import Path
import yaml
from pydantic import BaseModel


class Config(BaseModel):
    project: dict
    paths: dict
    data: dict
    ood_noise: dict
    teachers: dict
    embeddings: dict
    model: dict
    training: dict
    inference: dict
    api: dict


def load_config(path: str | Path = "configs/config.yaml") -> Config:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return Config(**raw)