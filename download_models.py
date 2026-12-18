"""Download the two official checkpoints and verify before installing."""
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
import shutil

MODELS = Path(__file__).resolve().parent / 'models'
CHECKPOINTS = {
    'edgetam.pt': (
        'https://huggingface.co/facebook/EdgeTAM/resolve/main/edgetam.pt',
        'ed2d4850b8792c239689b043c47046ec239b6e808a3d9b6ae676c803fd8780df',
    ),
    'sam2.1_hiera_tiny.pt': (
        'https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt',
        '7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69',
    ),
}


def digest(path):
    result = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def prepare(directory=MODELS):
    directory.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in CHECKPOINTS.items():
        path = directory / name
        if path.is_file() and digest(path) == expected:
            print('校验通过', name)
            continue
        print('正在下载', name, flush=True)
        with NamedTemporaryFile(dir=directory, suffix='.part', delete=False) as out:
            temp = Path(out.name)
        try:
            with urlopen(url, timeout=90) as response, temp.open('wb') as out:
                shutil.copyfileobj(response, out)
            if digest(temp) != expected:
                raise ValueError(f'{name} 校验失败，请检查下载来源并重试。')
            temp.replace(path)
            print('校验通过', name)
        finally:
            temp.unlink(missing_ok=True)


if __name__ == '__main__':
    prepare()
