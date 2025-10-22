from collections import defaultdict
from dotenv import load_dotenv, dotenv_values

load_dotenv()


class Config():

    def __init__(self, cfg: dict = {}):
        self._cfg = defaultdict(dict)
        self.merge_env()
        self.update(cfg)

    def __getattr__(self, key: str):
        if key in self._cfg:
            return self._cfg[key]
        raise AttributeError(f"Config object has no attribute {key}")
    
    def __setattr__(self, key: str, value):
        if key == '_cfg':
            super().__setattr__(key, value)
        else:
            self._cfg[key] = value

    def __getitem__(self, key):
        return self._cfg[key]

    def __setitem__(self, key, value):
        self._cfg[key] = value

    def merge_env(self):
        self._cfg.update(dotenv_values())

    def update(self, cfg: dict):
        self._cfg.update(cfg)

    def get(self, key: str, default=None):
        return self._cfg.get(key, default)
    
    def set(self, key: str, value):
        self._cfg[key] = value


config = Config()
