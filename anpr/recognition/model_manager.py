"""Load only explicitly installed, checksum-verified local files. No hub at runtime."""
import hashlib
import json
from pathlib import Path
import threading
import time


def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''): digest.update(block)
    return digest.hexdigest()


class ModelManager:
    def __init__(self, config):
        self.config=config
        self._models={}
        self._failures={}
        self._lock=threading.Lock()
        self.load_times={}

    def entry(self,name):
        manifest=self.config.path(self.config.model_manifest)
        entries=json.loads(manifest.read_text())['models']
        if name not in entries: raise FileNotFoundError(f'{name} not installed in model manifest')
        entry=entries[name]
        for item in entry['files']:
            path=self.config.path(item['path'])
            if not path.is_file() or sha256(path)!=item['sha256']:
                raise ValueError(f'Missing or checksum-mismatched {name} file: {path.name}')
        return entry

    def get(self,name,factory):
        with self._lock:
            if name in self._failures: raise RuntimeError(self._failures[name])
            if name not in self._models:
                start=time.perf_counter()
                try: self._models[name]=factory(self.entry(name))
                except Exception as exc:
                    self._failures[name]=f'{name}: {type(exc).__name__}: {exc}'
                    raise
                self.load_times[name]=(time.perf_counter()-start)*1000
            return self._models[name]

    def status(self):
        return {'loaded':list(self._models),'unavailable':dict(self._failures),'load_time_ms':dict(self.load_times)}

    def close(self):
        with self._lock: self._models.clear()
