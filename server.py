"""Loopback-only local inference. Only explicitly submitted JPEG frames enter a temporary directory."""
import base64,json,os,secrets,struct,tempfile,threading,traceback,webbrowser
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import cv2,numpy as np
from pack import package

ROOT=Path(__file__).resolve().parent
token=secrets.token_urlsafe(24)
busy=threading.Lock()
class Handler(BaseHTTPRequestHandler):
    def ok_host(self):
        return self.headers.get('Host')==addr
    def reply(self,data,status=200,kind='text/plain; charset=utf-8'):
        self.send_response(status)
        self.send_header('Content-Type',kind)
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Frame-Options','DENY')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Content-Length',str(len(data)))
        self.end_headers()
        self.wfile.write(data)
    def do_GET(self):
        if not self.ok_host(): return self.reply(b'',403)
        if self.path=='/':
            html=(ROOT/'ui.html').read_text().replace('__TOKEN__',token).replace('/*SAMPLE*/null',(ROOT/'sample.json').read_text())
            self.reply(html.encode(),kind='text/html; charset=utf-8')
        else:self.reply(b'',404)
    def do_POST(self):
        if not self.ok_host() or self.path!='/run' or self.headers.get('X-Job')!=token or self.headers.get('Origin')!='http://'+addr:return self.reply(b'',403)
        if not busy.acquire(False):return self.reply('模型正在运行，请稍后再试。'.encode(),409)
        sent=False
        def push(**kwargs):
            self.wfile.write(json.dumps(kwargs,separators=(',',':')).encode()+b'\n')
            self.wfile.flush()
        try:
            sz=int(self.headers.get('Content-Length',0))
            if not 0<sz<=24*1024*1024:return self.reply(b'Bad clip',413)
            req=json.loads(self.rfile.read(sz))
            key=req['key'];data=req['frames'];seed=int(req['seed'])
            if key not in ('edge','sam') or not (0<=seed<len(data)<=48):raise ValueError()
            self.send_response(200);self.send_header('Content-Type','application/x-ndjson');self.end_headers();sent=True
            push(status='正在准备本地模型…')
            from engine import track
            with tempfile.TemporaryDirectory(prefix='timemagic-') as tmp:
                frames=[]
                for i,f in enumerate(data):
                    raw=base64.b64decode(f,validate=True)
                    if len(raw)>600000 or not raw.startswith(b'\xff\xd8'):raise ValueError()
                    image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
                    if image is None or max(image.shape)>900 or image.size>1250000:raise ValueError()
                    frames.append(image)
                    (Path(tmp)/('%05d.jpg'%i)).write_bytes(raw)
                def progress(n,total):push(done=n,total=total)
                masks,secs=track(tmp,key,seed,req.get('box'),req.get('points'),req.get('labels'),progress)
                push(status='正在用未遮挡帧重建背景…')
                images=np.stack(frames)
                protection=req.get('protect')
                use_z=req.get('depth') is True
                use_ai=req.get('propainter') is True
                if req.get('repairModes') is True or protection or use_z or use_ai:
                    from enhance import enhance
                    manual=np.zeros_like(masks)
                    if protection:
                        seed2=int(protection['seed'])
                        if not 0<=seed2<len(data):
                            raise ValueError('保护帧超出范围')
                        def monitor(i,total):
                            push(status=f'独立追踪保护区域 · {i} / {total}')
                        manual,_=track(tmp,key,seed2,protection.get('box'),
                                       protection.get('points'),protection.get('labels'),monitor)
                    def update(mode,i,total):
                        label={'fast':'快速修复','fine':'精细修复和 PatchMatch'}.get(mode,mode)
                        push(status=f'{label} · {i+1} / {total}')
                    result=enhance(images,masks,secs,manual,use_z,use_ai,update)
                else:
                    result=package(images,masks,secs)
            push(result=result)
        except (BrokenPipeError,ConnectionResetError):pass
        except (FileNotFoundError,ImportError):
            traceback.print_exc()
            if sent:push(error='修复模型或依赖缺失，请按使用说明运行修复模型安装命令。')
            else:self.reply(b'Invalid request',400)
        except Exception:
            traceback.print_exc()
            if sent:push(error='推理失败，请检查终端日志，或缩短片段后再试。')
            else:self.reply(b'Invalid request',400)
        finally:busy.release()

if __name__=='__main__':
    server=ThreadingHTTPServer(('127.0.0.1',int(os.getenv('TIME_PORT','0'))),Handler)
    addr='127.0.0.1:'+str(server.server_port)
    print('时间魔术师  http://'+addr+'/    保持此窗口打开，按 Ctrl+C 退出。',flush=True)
    if os.getenv('TIME_OPEN','1')=='1':webbrowser.open('http://'+addr+'/')
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()
