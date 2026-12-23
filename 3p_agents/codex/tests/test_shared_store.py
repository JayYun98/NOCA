"""Contract tests: Codex lifecycle writes are readable by the native agent."""
import asyncio
import json
import os
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from noca_agent.config import ModelSettings
from noca_agent.store import Store, StoreError
from app import audit
from app.config import config
from app.runtime import Runtime, control_task
from app.task_channel import call
from app.model_proxy import model_proxy
import run_with_harness


def fake_runner(monkeypatch, runtime, action):
    async def start(*args, **kwargs):
        await action(runtime)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr('app.runtime.CodexRunner.start', start)
    monkeypatch.setattr('app.runtime.CodexRunner.wait', AsyncMock(return_value=0))


@pytest.fixture(autouse=True)
def environment(monkeypatch, tmp_path):
    monkeypatch.setenv('NOCA_WORKSPACE_ROOT', str(tmp_path / 'workspace'))
    monkeypatch.setattr(config, 'models', {'default': ModelSettings(model='test', base_url='https://example.test/v1')})


async def succeed(runtime):
    runtime.handle('intent', {'status': 'success', 'message': 'verified'})


def test_exact_schema_and_native_readback(tmp_path, monkeypatch, capsys):
    native = Store(tmp_path/'native', create=True)
    runtime = Runtime('task', tmp_path/'codex', 'Do work')
    fake_runner(monkeypatch, runtime, succeed)
    result = asyncio.run(runtime.run())
    assert result['status'] == 'succeeded'
    assert result['steps'][0]['output']['conclusion'] == 'verified'
    def schema(path):
        with sqlite3.connect(path) as db:
            assert db.execute('PRAGMA integrity_check').fetchone() == ('ok',)
            assert db.execute('PRAGMA foreign_key_check').fetchall() == []
            return db.execute('SELECT type,name,tbl_name,sql FROM sqlite_master ORDER BY name').fetchall(), db.execute('PRAGMA user_version').fetchone()
    assert schema(native.path) == schema(runtime.store.path)
    assert Store(runtime.root).read_task('task') == result
    events = Store(runtime.root).events('task')
    assert any(e['kind'] == 'runner_acquired' and e['data']['pid'] == os.getpid() for e in events)
    assert any(e['kind'] == 'audit' and e['data']['event'] == 'terminal_intent' for e in events)
    assert not list(runtime.root.rglob('manifest.json'))
    assert run_with_harness.main(['--state-dir', str(runtime.root), 'status', '--task-id', 'task']) == 0
    envelope = json.loads(capsys.readouterr().out)
    assert envelope['ok'] and envelope['data']['status'] == 'succeeded'
    with pytest.raises(StoreError, match='terminal_task'):
        asyncio.run(Runtime('task', runtime.root).run())


def test_event_tail_and_legacy_store(tmp_path, capsys, monkeypatch):
    store = Store(tmp_path, create=True)
    store.create_task('task', 'read events', 'sequential')
    with store.runner('task') as token:
        store.record_audit('task', token, {'value': 1})
    args = ['--state-dir', str(tmp_path), 'events', '--task-id', 'task', '--limit', '1']
    assert run_with_harness.main(args + ['--tail']) == 0
    assert json.loads(capsys.readouterr().out)['data']['events'] == store.events('task')[-1:]
    monkeypatch.delattr(Store, 'tail_events')
    assert run_with_harness.main(args + ['--tail']) == 2
    assert json.loads(capsys.readouterr().out)['error']['code'] == 'invalid_arguments'
    assert run_with_harness.main(args + ['--after', '0']) == 0
    assert json.loads(capsys.readouterr().out)['data']['events'] == store.events('task')[:1]


def test_feedback_response_resume_and_controls(tmp_path, monkeypatch):
    runtime = Runtime('feedback', tmp_path, 'Ask a question', approve_tools=True)
    async def ask(r):
        r.handle('set_browser_session', {'session_id': 'owned-browser'})
        r.handle('feedback', {'request_id': 'question', 'question': 'Which color?'})
    fake_runner(monkeypatch, runtime, ask)
    assert asyncio.run(runtime.run())['status'] == 'awaiting_input'
    native = Store(tmp_path)
    native.respond('feedback', 'question', {'answer': 'blue'})
    resumed = Runtime('feedback', tmp_path)
    async def check(r):
        assert r.approve_tools is True
        assert r.store.read_task('feedback')['checkpoint']['approve_tools'] is True
        assert r.handle('browser_session', {}) == 'owned-browser'
        assert 'blue' in r.prompt()[1]['content'] or any(q['response'] == {'answer':'blue'} for q in r.store.read_task('feedback')['requests'])
        await succeed(r)
    fake_runner(monkeypatch, resumed, check)
    result = asyncio.run(resumed.run())
    assert result['status'] == 'succeeded'
    assert result['requests'][0]['status'] == 'consumed'


@pytest.mark.parametrize('kind,expected', [('pause','paused'), ('stop','stopped')])
def test_control_during_run(tmp_path, monkeypatch, kind, expected):
    runtime = Runtime('controlled', tmp_path, 'Work')
    async def control(r):
        control_task(tmp_path, 'controlled', kind)
    fake_runner(monkeypatch, runtime, control)
    result = asyncio.run(runtime.run())
    assert result['status'] == expected
    assert result['requests'][0]['status'] == 'applied'
    if kind == 'pause':
        resumed = Runtime('controlled', tmp_path)
        fake_runner(monkeypatch, resumed, succeed)
        assert asyncio.run(resumed.run())['status'] == 'succeeded'


def test_replan_and_recovery(tmp_path, monkeypatch):
    runtime = Runtime('correction', tmp_path, 'Work')
    calls = []
    async def correct(r):
        calls.append(1)
        if len(calls) == 1:
            Store(tmp_path).queue_control('correction', 'update', 'replan', {'message': 'Check the receipt'})
        else:
            assert 'Check the receipt' in r.prompt()[1]['content']
            await succeed(r)
    fake_runner(monkeypatch, runtime, correct)
    assert asyncio.run(runtime.run())['status'] == 'succeeded'
    assert len(calls) == 2
    native = Store(tmp_path)
    with native.runner('recover', new_task=('Resume safely', 'sequential')):
        pass
    assert native.read_task('recover')['status'] == 'interrupted'
    resumed = Runtime('recover', tmp_path)
    fake_runner(monkeypatch, resumed, succeed)
    assert asyncio.run(resumed.run())['status'] == 'succeeded'


def test_ipc_audit_redaction_and_cursor(tmp_path, monkeypatch):
    from app.task_channel import TaskChannel
    monkeypatch.setenv('NOCA_PROVIDER_API_KEY', 'test-private-key')
    runtime = Runtime('audit', tmp_path, 'Observe')
    runtime.store = Store(tmp_path, create=True)
    runtime.run_id = 'test-run'
    async def exercise():
        with tempfile.TemporaryDirectory(prefix='codex-test-') as directory:
            socket_path = Path(directory)/'task.sock'
            monkeypatch.setenv('NOCA_TASK_SOCKET', str(socket_path))
            async with TaskChannel(socket_path, runtime.handle):
                await asyncio.gather(*(asyncio.to_thread(call, 'audit', {'event':'sample', 'text':'test-private-key', 'i':i}) for i in range(12)))
                await asyncio.to_thread(call, 'intent', {'status':'success', 'message':'done', 'run_id':''})
                assert socket_path.stat().st_mode & 0o777 == 0o600
    with runtime.store.runner('audit', new_task=('Observe', 'sequential')) as runtime.token:
        asyncio.run(exercise())
    events = Store(tmp_path).events('audit', limit=100)
    raw = json.dumps(events)
    assert 'test-private-key' not in raw and '[redacted]' in raw
    assert sum(e['kind'] == 'audit' for e in events) == 13
    assert all(e['data']['run_id'] == 'test-run' for e in events if e['kind'] == 'audit')
    first = Store(tmp_path).events('audit', limit=3)
    rest = Store(tmp_path).events('audit', after=first[-1]['seq'])
    assert first + rest == events


@pytest.mark.parametrize("configured", [False, True])
def test_model_proxy_counts_actual_requests_and_preserves_stream(tmp_path, configured):
    from noca_agent.config import ModelSettings
    settings = ModelSettings(model="test", base_url="http://localhost/v1", max_output_tokens=1234, temperature=0.2) if configured else None
    store = Store(tmp_path, create=True)
    async def exercise(token):
        forwarded = []
        async def upstream(reader, writer):
            header = await reader.readuntil(b'\r\n\r\n')
            forwarded.append(httpx.Headers(line.split(b':', 1) for line in header.split(b'\r\n')[1:] if b':' in line))
            assert b'POST /v1/responses ' in header
            size = int(next(line.split(b':', 1)[1] for line in header.split(b'\r\n') if line.lower().startswith(b'content-length:')))
            payload = json.loads(await reader.readexactly(size))
            if configured:
                assert payload['max_output_tokens'] == 1234 and payload['temperature'] == 0.2
            else:
                assert 'max_output_tokens' not in payload and 'temperature' not in payload
            event = b'data: {"type":"response.completed","response":{"id":"verified"}}\n\n'
            writer.write(b'HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n'+event)
            await writer.drain()
            writer.close()
        server = await asyncio.start_server(upstream, '127.0.0.1', 0)
        url = f'http://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1'
        async with server:
            async with model_proxy(url, lambda: store.reserve_model_request('model', token, None),
                                   lambda p: store.record_audit('model', token, p), settings) as proxy:
                async with httpx.AsyncClient(trust_env=False) as client:
                    for _ in range(2):
                        response = await client.post(proxy+'/responses', json={'model':'test','input':'hello','stream':True}, headers=[
                            ('Connection', 'X-Hop-One , keep-alive'), ('Connection', 'x-HOP-two'),
                            ('X-Hop-One', 'private'), ('X-Hop-Two', 'private'),
                            ('Keep-Alive', 'timeout=5'), ('Proxy-Authenticate', 'Basic'),
                            ('Proxy-Authorization', 'Basic private'), ('Proxy-Connection', 'keep-alive'),
                            ('TE', 'trailers'), ('Trailer', 'X-Checksum'), ('Upgrade', 'example'),
                            ('Accept-Encoding', 'gzip'), ('X-End-To-End', 'preserved'),
                        ])
                        assert response.status_code == 200 and 'verified' in response.text
                        sent = forwarded[-1]
                        assert not {'x-hop-one', 'x-hop-two', 'keep-alive', 'proxy-authenticate',
                                    'proxy-authorization', 'proxy-connection', 'te', 'trailer',
                                    'transfer-encoding', 'upgrade'} & set(sent)
                        assert sent['accept-encoding'].strip() == 'identity'
                        assert sent['x-end-to-end'].strip() == 'preserved'
                        assert 'x-hop' not in sent.get('connection', '').lower()
    with store.runner('model', new_task=('Work','sequential')) as token:
        asyncio.run(exercise(token))
    assert store.read_task('model')['used_requests'] == 2
    events = store.events('model')
    assert sum(e['kind']=='audit' and e['data']['event']=='model_response' for e in events) == 2


def test_codex_stream_fragments_and_secrets_use_native_audit(tmp_path, monkeypatch):
    from app.codex_runner import CodexRunner
    from app import audit
    monkeypatch.setenv('NOCA_PROVIDER_API_KEY', 'private-test-key')
    store = Store(tmp_path, create=True)
    runner = CodexRunner(tmp_path/'workspace')
    runner.audit_env = {'NOCA_TASK_ID':'stream', 'NOCA_RUNS_DIR':str(tmp_path)}
    runner.audit_run_id = 'run'
    class Fragmented:
        chunks = iter([b'{"type":"item.completed","text":"private-', b'test-key"}\n[1,2]\nplain ', b'error'])
        async def read(self, _size):
            return next(self.chunks, b'')
    with store.runner('stream', new_task=('Observe','sequential')) as token:
        monkeypatch.setattr(audit, '_sink', lambda p: store.record_audit('stream',token,p))
        destination = tmp_path/'codex.stdout.log'
        asyncio.run(runner._stream(Fragmented(), destination))
    rows = [e['data'] for e in store.events('stream') if e['kind']=='audit']
    assert len(rows)==3 and rows[0]['text']=='[redacted]'
    assert rows[1]['value']==[1,2] and rows[2]['text']=='plain error'
    assert 'private-test-key' not in destination.read_text()


def test_real_subprocess_proxy_ipc_and_usage(tmp_path, monkeypatch):
    import sys
    script = tmp_path/'fake-codex'
    script.write_text('#!'+sys.executable+'\n'+r'''
import os,sys,json,socket,urllib.request
sys.stdin.read()
url=next(json.loads(a.split('=',1)[1]) for a in sys.argv if a.startswith('model_providers.noca_proxy.base_url='))+'/responses'
request=urllib.request.Request(url,data=json.dumps({'model':'test','input':'hello'}).encode(),headers={'Content-Type':'application/json'})
with urllib.request.urlopen(request) as response:
    assert response.status==200
with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as client:
    client.connect(os.environ['NOCA_TASK_SOCKET'])
    client.sendall(json.dumps({'operation':'intent','payload':{'status':'success','message':'proxy and IPC verified'}}).encode()+b'\n')
    assert json.loads(client.makefile('rb').readline())['ok']
print(json.dumps({'type':'turn.completed'}))
''')
    script.chmod(0o700)
    monkeypatch.setattr(config.codex, 'binary', str(script))
    monkeypatch.setenv('NOCA_PROVIDER_API_KEY','test-key')
    monkeypatch.setenv('NOCA_CODEX_HOME',str(tmp_path/'home'))
    async def exercise():
        async def upstream(reader,writer):
            headers=await reader.readuntil(b'\r\n\r\n')
            body=json.dumps({'id':'response','usage':{'input_tokens':11,'output_tokens':7,'input_tokens_details':{'cached_tokens':3}}}).encode()
            writer.write(b'HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: '+str(len(body)).encode()+b'\r\nConnection: close\r\n\r\n'+body)
            await writer.drain()
            writer.close()
        server=await asyncio.start_server(upstream,'127.0.0.1',0)
        monkeypatch.setattr(config, 'models', {'default': ModelSettings(model='test', base_url=f'http://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1')})
        async with server:
            return await Runtime('subprocess',tmp_path/'state','Verify execution').run()
    result=asyncio.run(exercise())
    assert result['status']=='succeeded'
    assert result['used_requests']==1
    usage=result['steps'][0]['usage']
    assert usage['requests']==1 and usage['input_tokens']==11 and usage['output_tokens']==7 and usage['cache_read_tokens']==3


def test_proxy_shutdown_cancels_pending_upstream():
    async def exercise():
        started = asyncio.Event()
        audits = []
        async def hang(reader,writer):
            await reader.readuntil(b'\r\n\r\n')
            started.set()
            await reader.read()
            writer.close()
        server=await asyncio.start_server(hang,'127.0.0.1',0)
        async with server, httpx.AsyncClient(trust_env=False) as client:
            async with model_proxy(f'http://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1',lambda:None,audits.append) as proxy:
                request=asyncio.create_task(client.post(proxy+'/responses',json={'model':'test'}))
                await asyncio.wait_for(started.wait(),2)
            await asyncio.gather(request,return_exceptions=True)
        assert any(p['event']=='model_interrupted' for p in audits)
    asyncio.run(asyncio.wait_for(exercise(),5))


def test_recover_lost_runner_with_pending_pause(tmp_path, monkeypatch):
    store = Store(tmp_path, create=True)
    with store.runner('lost', new_task=('Work', 'sequential')):
        store.queue_control('lost', 'pause-before-loss', 'pause')
    runtime = Runtime('lost', tmp_path)
    fake_runner(monkeypatch, runtime, succeed)
    result = asyncio.run(runtime.run())
    assert result['status'] == 'paused'
    assert result['requests'][0]['status'] == 'applied'


def test_runtime_error_settles_codex_child(tmp_path, monkeypatch):
    runtime = Runtime('cleanup', tmp_path, 'Work')
    started = False
    stopped = asyncio.Event()
    original_controls = runtime.controls

    async def start(*args, **kwargs):
        nonlocal started
        started = True
        return SimpleNamespace(returncode=None)

    async def wait(*args):
        await stopped.wait()
        return -9

    def stop(*args, **kwargs):
        assert kwargs['force'] is True
        stopped.set()

    def controls():
        if started:
            raise RuntimeError('simulated runtime failure')
        return original_controls()

    monkeypatch.setattr('app.runtime.CodexRunner.start', start)
    monkeypatch.setattr('app.runtime.CodexRunner.wait', wait)
    monkeypatch.setattr('app.runtime.CodexRunner.stop', stop)
    monkeypatch.setattr(runtime, 'controls', controls)
    with pytest.raises(RuntimeError, match='simulated runtime failure'):
        asyncio.run(runtime.run())
    assert stopped.is_set()
    assert Store(tmp_path).read_task('cleanup')['status'] == 'interrupted'
