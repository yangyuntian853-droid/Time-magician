"""Optional model installation. Download official releases and check pinned hashes."""
import argparse
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile
import shutil
from urllib.request import urlopen
from download_models import digest, MODELS

REV='326782529a63d997cab80ab21439b92ed422b3d3'
DEPTH='https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf/resolve/5426e4f0f36572d16453bbda7a8389317b1bef99/'
PP='https://github.com/sczhou/ProPainter/releases/download/v0.1.0/'
FILES={
    'pp':('pp-weights',PP,{
        'ProPainter.pth':'12c070c4b48f374c91d8a2a17851140b85c159621080989f9e191bbc18bd6591',
        'raft-things.pth':'fcfa4125d6418f4de95d84aec20a3c5f4e205101715a79f193243c186ac9a7e1',
        'recurrent_flow_completion.pth':'22939a1a7900da878dbe1ccd011d646b1bfb30b8290039d8ff0e0c2fefbfd283'}),
    'depth':('depth-small',DEPTH,{
        'config.json':'c56698d3643dde1f83ea2212759e6b31a22b8f827246a36dd007ee8a22b3ff75',
        'model.safetensors':'3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70'})
}


def verify(key, install=False):
    folder,base,entries=FILES[key]
    if key=='pp':
        repo=MODELS/'ProPainter'
        if install and not repo.exists():
            subprocess.run(['git','clone','--no-checkout','https://github.com/sczhou/ProPainter.git',str(repo)],check=True)
            subprocess.run(['git','-C',str(repo),'checkout','--detach',REV],check=True)
        if not (repo/'model/propainter.py').exists():
            raise FileNotFoundError('缺少 ProPainter 源码')
        if subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()!=REV:
            raise ValueError('ProPainter 版本不匹配')
    for name, expected in entries.items():
        path=MODELS/folder/name
        if path.is_file() and digest(path)==expected:
            continue
        if not install:
            raise FileNotFoundError(f'{name} 缺失或校验失败')
        path.parent.mkdir(parents=True,exist_ok=True)
        print('下载',name,flush=True)
        with NamedTemporaryFile(dir=path.parent,suffix='.part',delete=False) as out:
            tmp=Path(out.name)
            try:
                with urlopen(base+name,timeout=120) as r:
                    shutil.copyfileobj(r,out)
                out.close()
                if digest(tmp)!=expected:
                    raise ValueError(f'{name} 校验失败')
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='为本地非商业实验安装修复模型')
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--model',choices=['depth','pp','all'],default='all')
    args=parser.parse_args()
    for item in FILES if args.model=='all' else [args.model]:
        verify(item,not args.check)
        print('校验通过',item)
