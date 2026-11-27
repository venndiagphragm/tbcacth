"""Hosted TBCatch API for a Hugging Face Gradio Space."""
from pathlib import Path
import json,os,secrets,threading
from urllib.parse import urlsplit
os.environ.setdefault('GRADIO_SSR_MODE','False')

import gradio as gr
try:
    import spaces
except ModuleNotFoundError:
    class _Spaces:
        @staticmethod
        def GPU(function=None,**_):
            return function if function is not None else lambda decorated:decorated
    spaces=_Spaces()
from fastapi import FastAPI,Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

HERE=Path(__file__).resolve().parent
MAX_BODY=8_500_000
_PREDICTOR=None


@spaces.GPU(duration=60)
def gpu_analyze(payload):
    if _PREDICTOR is None:raise RuntimeError('Model is not initialized.')
    return _PREDICTOR.analyze(payload)




def cloud_settings():
    origin=os.environ.get('TBCATCH_PUBLIC_ORIGIN','')
    key=os.environ.get('TBCATCH_PROXY_KEY','')
    try:
        parsed=urlsplit(origin)
        valid_origin=(parsed.scheme=='https' and bool(parsed.hostname) and not parsed.username and not parsed.password and
                      not parsed.path and not parsed.query and not parsed.fragment and parsed.netloc==parsed.hostname)
    except ValueError:valid_origin=False
    if not valid_origin:raise RuntimeError('Missing or invalid TBCATCH_PUBLIC_ORIGIN.')
    if len(key)!=43 or any(c not in 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-' for c in key):
        raise RuntimeError('Missing or invalid TBCATCH_PROXY_KEY.')
    return origin,key


def create_api(predictor,public_origin,proxy_key,demo_path=None,run_analysis=None):
    api=FastAPI(title='TBCatch Research API',docs_url=None,redoc_url=None,openapi_url=None)
    demo_path=Path(demo_path or HERE/'demo.json');run_analysis=run_analysis or predictor.analyze

    def response(status,data):return JSONResponse(data,status_code=status)
    def secure(result):
        result.headers['Cache-Control']='no-store'
        result.headers['X-Content-Type-Options']='nosniff'
        result.headers['Referrer-Policy']='no-referrer'
        return result

    @api.middleware('http')
    async def protect_api(request,call_next):
        if request.url.path.startswith('/api/'):
            supplied=request.headers.get('X-TBCatch-Proxy-Key','')
            if not secrets.compare_digest(supplied,proxy_key):return secure(response(403,{'error':'Request rejected.'}))
            if request.method=='POST' and request.headers.get('Origin')!=public_origin:
                return secure(response(403,{'error':'Request rejected.'}))
        return secure(await call_next(request))

    @api.get('/api/health')
    async def health():return predictor.status()

    @api.get('/api/demo')
    async def demo():
        if not demo_path.is_file():return response(503,{'error':'Data demo belum tersedia.'})
        return json.loads(demo_path.read_text(encoding='utf-8'))

    @api.post('/api/analyze')
    async def analyze(request:Request):
        if request.headers.get('Content-Type','').split(';')[0]!='application/json':
            return response(415,{'error':'Request format must be JSON.'})
        try:length=int(request.headers.get('Content-Length','0'))
        except ValueError:return response(400,{'error':'Invalid request size.'})
        if not 0<length<=MAX_BODY:return response(413,{'error':'Audio is too large. Use a recording up to 30 seconds.'})
        body=await request.body()
        if len(body)!=length or len(body)>MAX_BODY:return response(400,{'error':'Invalid request size.'})
        if not predictor.lock.acquire(blocking=False):
            return response(409,{'error':'Another check-in is being processed. Try again in a moment.'})
        try:
            payload=json.loads(body)
            if not isinstance(payload,dict):raise ValueError('Invalid request.')
            if not predictor.ready:return response(503,{'error':predictor.error or 'The model is loading. Wait for the ready status.'})
            return await run_in_threadpool(run_analysis,payload)
        except (ValueError,TypeError,KeyError) as exc:return response(400,{'error':str(exc)})
        except Exception:
            import traceback
            traceback.print_exc();return response(500,{'error':'Analysis did not finish. Try again later.'})
        finally:predictor.lock.release()

    return api


def create_app(predictor=None,public_origin=None,proxy_key=None,demo_path=None):
    global _PREDICTOR
    if public_origin is None or proxy_key is None:public_origin,proxy_key=cloud_settings()
    managed=predictor is None
    if managed:
        from prototype.inference import Predictor
        predictor=Predictor(device='cuda' if os.environ.get('SPACES_ZERO_GPU') else 'cpu')
        _PREDICTOR=predictor;threading.Thread(target=predictor.initialize,daemon=True).start()
    api=create_api(predictor,public_origin,proxy_key,demo_path,gpu_analyze if managed else predictor.analyze)
    with gr.Blocks(title='TBCatch Research API') as status_page:
        gr.Markdown('# TBCatch Research API\nBackend inference untuk frontend TBCatch. Gunakan aplikasi pada domain Vercel yang dikonfigurasi.')
    return gr.mount_gradio_app(api,status_page,path='/')


def main():
    import uvicorn
    uvicorn.run(create_app(),host='0.0.0.0',port=7860,log_level='info')


if __name__=='__main__':main()
