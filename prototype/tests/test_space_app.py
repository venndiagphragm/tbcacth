"""Hosted Gradio Space API contract."""
from pathlib import Path
import json,sys,tempfile,threading,unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
try:
    from fastapi.testclient import TestClient
    from prototype.space_app import create_api,create_app
except ModuleNotFoundError:
    TestClient=create_api=create_app=None


@unittest.skipIf(create_api is None,'Gradio Space dependencies are not installed')
class HostedSpaceContractTests(unittest.TestCase):
    def test_proxy_key_and_origin_protect_public_api(self):
        proxy='A'*43;origin='https://public.example'
        class Stub:
            ready=True
            error=None
            def __init__(self):self.lock=threading.Lock()
            def status(self):return {'ready':True,'error':None}
            def analyze(self,request):return {'accepted':request=={}}
        with tempfile.TemporaryDirectory() as directory:
            demo=Path(directory)/'demo.json';demo.write_text(json.dumps({'demo':True}),encoding='utf-8')
            key={'X-TBCatch-Proxy-Key':proxy}
            with TestClient(create_api(Stub(),origin,proxy,demo)) as client:
                self.assertEqual(client.get('/api/demo').status_code,403)
                health=client.get('/api/health',headers=key)
                self.assertEqual(health.status_code,200);self.assertTrue(health.json()['ready'])
                self.assertEqual(health.headers['Cache-Control'],'no-store')
                self.assertEqual(client.get('/api/demo',headers=key).json(),{'demo':True})
                wrong={**key,'Origin':'https://evil.example'}
                self.assertEqual(client.post('/api/analyze',headers=wrong,json={}).status_code,403)
                allowed={**key,'Origin':origin}
                result=client.post('/api/analyze',headers=allowed,json={})
                self.assertEqual(result.status_code,200);self.assertEqual(result.json(),{'accepted':True})
            with TestClient(create_app(Stub(),origin,proxy,demo)) as mounted:
                page=mounted.get('/')
                self.assertEqual(page.status_code,200);self.assertIn('TBCatch Research API',page.text)


if __name__=='__main__':unittest.main()
