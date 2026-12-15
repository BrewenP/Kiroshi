from dotenv import load_dotenv

from kiroshi.config import register_configs

CONFIG_PATH = "../configs"
CONFIG_NAME = "config"


def prepare() -> None:
    load_dotenv()
    register_configs()
