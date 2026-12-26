"""Actual browser UI with fixture public HTTP/SSE API; no training/runtime imports."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
import json
import threading
import time
from urllib.parse import parse_qs, urlparse

import pytest
from playwright.sync_api import sync_playwright

from hypergan.metrics_reducer import Reducer, assets

MAP = 'a' * 64
VIEW = 'b' * 64
DEFINITION = 'c' * 64
LINEAGE = 'd' * 64
RUN = 'fixture-run'
METRICS = {'loss/g_total': 'Generator total', 'loss/d_total': 'Discriminator total',
           'loss/gradient_penalty':'D gradient penalty contribution'}


@pytest.fixture
def viewer():
    reducer = Reducer()
    control = {'paths': [], 'streams': [], 'step': 2, 'pending': False, 'release': False,
               'status': 'running',
               'artifacts': {}, 'assets': {}, 'artifact_revision': 0}
    condition = threading.Condition()
    def frame(step):
        values = {'loss/g_total': 1 / step, 'loss/d_total': -.5 if step == 2 else 2 / step,
                  'loss/gradient_penalty':.01 * step}
        return {'stream_id': f'projection:{MAP}', 'cursor': f'cursor:{step}', 'frame': {
            'map_revision': MAP, 'projection_sequence': step,
            'source': {'run_id': RUN, 'attempt_id': 'attempt-1'},
            'emissions': [{'id': f'{step*10+i:064x}', 'key':[metric,'attempt-1',step],
                           'definition_hash':DEFINITION,'value':value}
                          for i,(metric,value) in enumerate(values.items())]}}
    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'
        def log_message(self, *args): pass
        def send(self, status, value, mime='application/json'):
            body=value if isinstance(value,bytes) else json.dumps(value).encode()
            self.send_response(status);self.send_header('Content-Type',mime)
            self.send_header('Content-Length',len(body));self.end_headers();self.wfile.write(body)
        def do_POST(self):
            length=int(self.headers.get('Content-Length') or 0)
            request=json.loads(self.rfile.read(length)) if length else {}
            if self.path=='/api/v1/session':
                if request!={'token':'fixture-secret'}:
                    return self.send(401,{'error':'Invalid session token'})
                body=b'{"ok":true}';self.send_response(200);self.send_header('Set-Cookie','session=valid; HttpOnly; SameSite=Strict; Path=/')
                self.send_header('Content-Type','application/json');self.send_header('Content-Length',len(body));self.end_headers();self.wfile.write(body)
                return
            if 'session=valid' not in self.headers.get('Cookie',''):return self.send(401,{'error':'Session required'})
            if self.path in (f'/api/v1/runs/{RUN}/stop',f'/api/v1/runs/{RUN}/checkpoint',f'/api/v1/runs/{RUN}/sample'):
                action=self.path.rsplit('/',1)[-1]
                control.setdefault('posts',[]).append(self.path)
                return self.send(200,control.get(f'{action}_response',{'ok':True,'action':action,'run_id':RUN,'request_id':'req-1','status':'pending'}))
            return self.send(404,{'error':'Not found'})
        def do_GET(self):
            parsed=urlparse(self.path);path=parsed.path;query=parse_qs(parsed.query,keep_blank_values=True)
            control['paths'].append(self.path)
            if path=='/' or path.startswith('/runs/'): return self.send(200,files('hypergan.web_assets').joinpath('index.html').read_bytes(),'text/html')
            if path.startswith('/assets/') or path.startswith('/reducers/'):
                resource=(files('hypergan.web_assets') if path.startswith('/assets/') else assets()).joinpath(path.rsplit('/',1)[-1])
                mime='text/javascript' if path.endswith('.js') else 'text/css' if path.endswith('.css') else 'image/png' if path.endswith('.png') else 'image/svg+xml' if path.endswith('.svg') else 'font/woff2' if path.endswith('.woff2') else 'application/wasm' if path.endswith('.wasm') else 'application/octet-stream'
                return self.send(200,resource.read_bytes(),mime)
            if 'session=valid' not in self.headers.get('Cookie',''):return self.send(401,{'error':'Session required'})
            if path=='/api/v1/capabilities':return self.send(200,{'run_id':None if control.get('waiting') else RUN,'reducer':reducer.spec})
            if path==f'/api/v1/runs/{RUN}':
                run={'run_id':RUN,'status':control['status'],'steps':control['step'],'last_durable_step':1,'total_steps':100,'config':{'name':'Color / reference study'}}
                if control.get('progress',True):
                    run.update(steps_per_second=12.5,training_seconds=5025.4,samples_seen=control['step']*32,global_batch_size=32)
                if control.get('run_extra'):
                    run.update(control['run_extra'])
                return self.send(200,run)
            if f'/api/v1/runs/{RUN}/requests/' in path:
                req_id=path.rsplit('/',1)[-1]
                control.setdefault('request_polls',[]).append(req_id)
                receipt=control.get('requests',{}).get(req_id)
                return self.send(404,{'error':'Not found'}) if receipt is None else self.send(200,receipt)
            if path.endswith('/metrics/catalog'):return self.send(200,{'schema_version':1,'metrics':{metric:(label if isinstance(label,dict) else {'label':label,'kind':'scalar','definition_hash':DEFINITION})for metric,label in control.get('catalog',METRICS).items()}})
            if path.endswith('/artifacts/files'):
                return self.send(200, {'schema_version': 1, 'run_id': RUN, 'max_preview_bytes': 262144,
                                       'truncated_list': False, 'files': control.get('artifact_files', [])})
            if '/artifacts/' in path:
                time.sleep(control.get('asset_delay',{}).get(path.rsplit('/',1)[-1],0))
                asset=control['assets'].get(path.rsplit('/',1)[-1])
                mime='application/json' if asset and asset[:1]==b'{' else 'image/png'
                return self.send(404,{'error':'Not found'}) if asset is None else self.send(200,asset,mime)
            if path.endswith('/artifacts'):return self.send(200,{'schema_version':1,'artifacts':control['artifacts']})
            if path.endswith('/model'):
                return self.send(200,control['model']) if control.get('model') else self.send(404,{'error':'No model configuration recorded for this run'})
            if path.endswith('/views'):return self.send(200,{'map_revision':MAP,**control.get('views_extra',{})})
            if path.endswith('/events'):
                sid=query.get('stream_id',[''])[0]
                if sid in control.get('eval_events',{}):
                    return self.send(200,{'events':[control['eval_events'][sid]],'has_more':False,'partial_tail':False})
                return self.send(200,{'events':[],'has_more':False,'partial_tail':False})
            if path.endswith('/bootstrap'):
                if control['pending'] and not control['release']:return self.send(202,{'status':'pending'})
                selected=query.get('series',[''])[0].split(',');bucket=int(query['bucket_steps'][0]);groups={}
                for step in range(1,control['step']+1):
                    if step<int(query.get('step_from',['0'])[0]) or step>int(query.get('step_to',['9007199254740991'])[0]):continue
                    for emission in frame(step)['frame']['emissions']:
                        if emission['key'][0] not in selected:continue
                        key=[emission['key'][0],DEFINITION,'attempt-1',step//bucket*bucket];encoded=json.dumps(key)
                        old=groups.get(encoded,{'key':key,'state':reducer.identity('envelope/v1')})
                        old['state']=reducer.add(old['state'],[{'value':emission['value'],'position':[step,emission['id']]}]);groups[encoded]=old
                return self.send(200,{'schema_version':1,'run_id':RUN,'map_revision':MAP,'view_revision':VIEW,'module_sha256':reducer.module_sha256,
                    'lineage_revision':LINEAGE,'lineage':[{'attempt_id':'attempt-1','through_step':None}], 'bucket_steps':bucket,
                    'groups':list(groups.values()),'cursor':f'cursor:{control["step"]}','projection_sequence':control['step'],'coverage':{'complete':True}})
            if path.endswith('/stream'):
                cursor=query.get('cursor',['cursor:0'])[0];control['streams'].append(cursor)
                self.send_response(200);self.send_header('Content-Type','text/event-stream');self.send_header('Connection','close');self.end_headers()
                def emit(name,value):
                    self.wfile.write(f'event: {name}\ndata: {json.dumps(value)}\n\n'.encode());self.wfile.flush()
                try:
                    emit('ready',{})
                    next_step=int(cursor.split(':')[-1])+1
                    deadline=time.monotonic()+15
                    sent_ready=False
                    published=control['artifact_revision']
                    while time.monotonic()<deadline:
                        with condition:condition.wait(.03)
                        if path=='/api/v1/stream':
                            if not control.get('waiting'):emit('metadata',{'run_id':RUN});return
                            continue
                        if control['artifact_revision']!=published:
                            published=control['artifact_revision'];emit('artifacts',{'revision':f'{published:064x}'})
                        if control['release'] and not sent_ready:emit('bootstrap_ready',{});sent_ready=True
                        if control['step']>=next_step:
                            emit('frame',frame(next_step));next_step+=1
                        if control.get('gap_at') and next_step > control['gap_at']:
                            control.pop('gap_at');emit('gap',{'reason':'replay_budget_exceeded'});return
                        if control.get('disconnect') and cursor!='cursor:0':control['disconnect']=False;return
                except (BrokenPipeError,ConnectionResetError):pass
                return
            return self.send(404,{'error':'Not found'})
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    try:
        with sync_playwright() as playwright:
            browser=playwright.chromium.launch();page=browser.new_page(viewport={'width':1440,'height':1000})
            errors=[];page.on('pageerror',lambda error:errors.append(str(error)))
            page.on('console',lambda msg:errors.append(msg.text) if 'Content Security Policy' in msg.text else None)
            page.goto(f'http://127.0.0.1:{server.server_port}')
            yield page,control,condition,errors
            browser.close()
    finally:server.shutdown();thread.join(timeout=5);server.server_close()


def login(page, *, projection=2):
    page.get_by_label('Session token',exact=True).fill('fixture-secret')
    page.get_by_role('button',name='Open workspace').click()
    page.locator(f'#stream-position[data-projection="{projection}"]').wait_for()


def test_login_plots_live_ack_reconnect_and_exact_table(viewer,tmp_path):
    page,control,condition,errors=viewer
    assert page.locator('#workspace').is_hidden()
    login(page)
    assert page.locator('#g-loss').inner_text()=='0.5'
    assert page.locator('#d-loss').inner_text()=='-0.5'
    assert page.locator('.chart-canvas canvas').count()==3
    page.locator('.data-table summary').click()
    assert '0.5' in page.locator('#values-table').inner_text()
    with condition:control['step']=3;condition.notify_all()
    page.locator('#stream-position[data-projection="3"]').wait_for()
    page.locator('#values-table').filter(has_text='0.3333333333333333').wait_for()
    with condition:control['disconnect']=True;condition.notify_all()
    page.locator('#connection').filter(has_text='Disconnected').wait_for()
    page.locator('#connection').filter(has_text='Live stream').wait_for(timeout=5000)
    assert 'cursor:3' in control['streams']
    assert not any('fixture-secret' in path for path in control['paths'])
    page.screenshot(path=str(tmp_path/'viewer-desktop.png'),full_page=True)
    assert not errors


@pytest.mark.parametrize('status,label',[('running','Training'),('failed','Failed'),('quiesced','Quiesced')])
def test_status_badge_reads_in_plain_words_beside_a_labelled_run_id(viewer,status,label):
    page,control,condition,errors=viewer
    control['status']=status;login(page)
    badge=page.locator('#run-status')
    # text_content, not inner_text: the badge is uppercased by the stylesheet.
    assert badge.text_content()==label
    assert badge.get_attribute('data-status')==status
    assert page.locator('#run-id').text_content()==RUN
    assert page.locator('.run-identity').text_content().strip().startswith('Run id')
    page.get_by_role('button',name='Copy',exact=True).click()
    # Either the clipboard took it, or the id was selected for a keystroke.
    page.locator('#run-id-status:not(:empty)').wait_for()
    assert 'opy' in page.locator('#run-id-status').text_content()
    assert not errors


def test_select_search_symlog_smoothing_range_and_responsive_accessibility(viewer):
    page,control,condition,errors=viewer;login(page)
    page.get_by_label('Search metrics').fill('generator')
    assert page.locator('.metric-option').count()==1
    page.get_by_label('Search metrics').fill('')
    page.locator('#scale').select_option('symlog')
    assert page.locator('#d-loss').inner_text()=='-0.5'
    assert 'excluded' not in page.locator('#charts').inner_text()
    page.locator('#smoothing').select_option('0.2')
    assert page.get_by_text('EMA uses visible envelope points;',exact=False).count()==3
    page.locator('#scale').select_option('linear')
    assert page.locator('.chart-canvas canvas').count()==3
    page.locator('#scale').select_option('symlog')
    page.locator('#step-from').fill('2');page.locator('#step-to').fill('2');page.get_by_role('button',name='Apply range').click()
    page.locator('#stream-position[data-projection="2"]').wait_for()
    assert any('step_from=2' in path and 'step_to=2' in path for path in control['paths'])
    page.set_viewport_size({'width':390,'height':844})
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
    page.get_by_role('button',name='Clear',exact=True).click()
    assert page.locator('#empty').is_visible()
    assert page.locator('.chart-canvas canvas').count()==0
    assert not errors


def test_theme_change_preserves_metrics_stream_and_live_progress(viewer):
    page, control, condition, errors = viewer
    login(page)
    progress = page.get_by_role('progressbar', name='Training progress')
    assert progress.evaluate('p => [p.value, p.max]') == [2, 100]
    initial = len(control['streams'])
    page.get_by_role('button', name='Switch to light theme').click()
    assert page.locator('.chart-canvas canvas').count() == 3
    assert page.locator('html').evaluate('el => getComputedStyle(el).colorScheme') == 'light'
    assert page.locator('#g-loss').inner_text() == '0.5'
    with condition:
        control['step'] = 3
        condition.notify_all()
    page.locator('#stream-position[data-projection="3"]').wait_for()
    assert progress.evaluate('p => p.value') == 3
    assert len(control['streams']) == initial
    page.get_by_role('link', name='Learning curves', exact=True).click()
    page.locator('#section-nav a[href="#learning-curves"][aria-current="location"]').wait_for(timeout=5000)
    assert not errors


def test_pending_history_waits_for_stream_notification_without_polling(viewer):
    page,control,condition,errors=viewer
    control['pending']=True
    page.get_by_label('Session token',exact=True).fill('fixture-secret');page.get_by_role('button',name='Open workspace').click()
    page.locator('#coverage').filter(has_text='waiting for stream notification').wait_for()
    count=sum('/bootstrap?' in path for path in control['paths'])
    page.wait_for_timeout(300)
    assert sum('/bootstrap?' in path for path in control['paths'])==count
    with condition:control['release']=True;condition.notify_all()
    page.locator('#stream-position[data-projection="2"]').wait_for()
    assert page.locator('#g-loss').inner_text()=='0.5'
    assert not errors


def test_server_waiting_for_run_activates_from_global_stream(viewer):
    page,control,condition,errors=viewer
    control['waiting']=True
    page.get_by_label('Session token',exact=True).fill('fixture-secret');page.get_by_role('button',name='Open workspace').click()
    page.locator('#run-name').filter(has_text='Waiting for training').wait_for()
    count=control['paths'].count('/api/v1/capabilities')
    page.wait_for_timeout(300)
    assert control['paths'].count('/api/v1/capabilities')==count
    with condition:control['waiting']=False;condition.notify_all()
    page.locator('#stream-position[data-projection="2"]').wait_for()
    assert not errors


def test_worker_stages_whole_frame_and_ignores_replay(viewer):
    page,control,condition,errors=viewer;login(page)
    result=page.evaluate('''async ({map,definition,run})=>{
      const response=await fetch(`/api/v1/runs/${run}/views/${map}/bootstrap?series=loss%2Fg_total&bucket_steps=10`);
      const bootstrap=await response.json();const worker=new Worker('/assets/view-worker.js',{type:'module'});let id=0;
      const call=message=>new Promise((resolve,reject)=>{const timer=setTimeout(()=>reject(new Error('Worker fixture deadline')),5000);worker.onmessage=({data})=>{clearTimeout(timer);resolve(data);};worker.postMessage({...message,id:++id});});
      try{
        const initial=await call({op:'bootstrap',bootstrap,selected:['loss/g_total']});
        const emission={id:'f'.repeat(64),key:['loss/g_total','attempt-1',3],definition_hash:definition,value:3};
        const envelope={stream_id:`projection:${map}`,cursor:'cursor:3',frame:{map_revision:map,projection_sequence:3,source:{run_id:run,attempt_id:'attempt-1'},emissions:[emission,{...emission,value:'bad'}]}};
        const failed=await call({op:'frame',envelope});
        envelope.frame.emissions=[emission];const complete=await call({op:'frame',envelope});
        const duplicate=await call({op:'frame',envelope});
        envelope.frame.projection_sequence=5;const gap=await call({op:'frame',envelope});
        return {initial,failed,complete,duplicate,gap};
      }finally{worker.terminate();}
    }''',{'map':MAP,'definition':DEFINITION,'run':RUN})
    assert 'error' in result['failed']
    assert result['complete']['ok']['groups'][0]['value']['count']==3
    assert result['complete']['ok']['cursor']=='cursor:3'
    assert result['duplicate']['ok']['replay'] is True
    assert result['duplicate']['ok']['groups']==[]
    assert 'Coverage gap' in result['gap']['error']
    assert not errors


def test_delivery_gap_keeps_reduced_state_and_resumes_acknowledged_cursor(viewer):
    page, control, condition, errors = viewer
    login(page)
    page.locator('#stream-position[data-projection="2"]').wait_for()
    initial_requests = sum('/bootstrap?' in path for path in control['paths'])
    control['gap_at'] = 4
    control['step'] = 7
    with condition:
        condition.notify_all()
    page.locator('#stream-position[data-projection="7"]').wait_for()
    assert 'cursor:4' in control['streams']
    assert sum('/bootstrap?' in path for path in control['paths']) == initial_requests
    assert not errors


def test_named_samples_group_with_latest_image_and_history_slider(viewer):
    """Samples are indexed by name; images show the newest with a scrubber."""
    from hypergan.image_grids import encode_png
    page, control, condition, errors = viewer
    def image(identifier, name, step, pixel):
        control['assets'][identifier] = encode_png(pixel, 1, 1, 3, {'step': step})
        control['artifacts'][identifier] = {
            'role': 'sample', 'modality': 'image', 'media_type': 'image/png', 'name': name,
            'bytes': len(control['assets'][identifier]), 'width': 1, 'height': 1,
            'provenance': {'step': step, 'sample_sequence': step // 10, 'name': name}}
    image('g-10', 'g', 10, bytes([255, 0, 0]))
    image('g-30', 'g', 30, bytes([0, 0, 255]))
    image('g-20', 'g', 20, bytes([0, 255, 0]))
    image('x-30', 'x', 30, bytes([255, 255, 255]))
    control['artifacts']['numbers-30'] = {
        'role': 'sample', 'modality': 'tensor', 'media_type': 'application/json', 'name': 'g',
        'bytes': 32, 'shape': [1, 2], 'provenance': {'step': 30, 'sample_sequence': 3, 'name': 'g'}}
    login(page)
    items = page.locator('#artifact-items li')
    items.first.wait_for()
    assert items.count() == 2
    # One card per named picture; the tensor behind a grid is not a card of its own.
    assert [items.nth(i).get_attribute('data-sample') for i in range(2)] == ['g', 'x']
    assert [items.nth(i).get_attribute('data-modality') for i in range(2)] == ['image', 'image']
    assert page.locator('#artifact-items li[data-modality="tensor"]').count() == 0
    assert page.locator('#artifact-items img.image-grid').count() == 2
    generated = page.locator('#artifact-items li[data-sample="g"][data-modality="image"]')
    assert generated.locator('strong.sample-name').inner_text() == 'g'
    # Only the most recent generated image is shown by default.
    assert generated.locator('img').get_attribute('src').endswith('/artifacts/g-30')
    # The picture is named as a picture; its numbers are a secondary download.
    assert 'Image grid · Step 30' in generated.locator('span').first.inner_text()
    raw = generated.get_by_role('link', name='Download raw tensor (JSON, shape 1 × 2)', exact=True)
    assert raw.get_attribute('href').endswith('/artifacts/numbers-30')
    assert 'same sample as numbers' in generated.locator('.sample-note').inner_text()
    assert 'Version 3 of 3' in generated.locator('.sample-position').inner_text()
    assert 'step 30' in generated.locator('.sample-position').inner_text()
    assert 'latest' in generated.locator('.sample-position').inner_text()
    assert generated.get_by_role('button', name='Latest').is_hidden()
    # A single version needs no history control.
    assert page.locator('li[data-sample="x"] input[type="range"]').count() == 0
    slider = generated.locator('input[type="range"]')
    assert slider.get_attribute('aria-label') == 'g sample history'
    assert (slider.get_attribute('min'), slider.get_attribute('max')) == ('0', '2')
    # The slider scrubs back through earlier versions with the keyboard.
    slider.focus()
    page.keyboard.press('Home')
    generated.locator('.sample-position').filter(has_text='Version 1 of 3 · step 10').wait_for()
    generated.locator('img[src$="/artifacts/g-10"]').wait_for()
    assert generated.get_by_role('button', name='Latest').is_visible()
    # An older picture published no numbers of its own, so it offers no tensor.
    assert generated.get_by_role('link', name='Download raw tensor (JSON, shape 1 × 2)').count() == 0
    assert generated.locator('.sample-note').count() == 0
    page.keyboard.press('ArrowRight')
    generated.locator('.sample-position').filter(has_text='Version 2 of 3 · step 20').wait_for()
    generated.locator('img[src$="/artifacts/g-20"]').wait_for()
    assert 'Image grid · Step 20' in generated.locator('span').first.inner_text()
    generated.get_by_role('button', name='Latest').click()
    generated.locator('.sample-position').filter(has_text='Version 3 of 3').wait_for()
    generated.locator('img[src$="/artifacts/g-30"]').wait_for()
    assert raw.is_visible()
    page.wait_for_function(
        "() => [...document.querySelectorAll('#artifact-items img')].every(i => i.naturalWidth === 1)")
    assert not errors


def test_numerical_run_names_its_raw_tensors_and_final_sample(viewer):
    """A run without pictures keeps its tensors, said in words rather than 'sample · tensor'."""
    page, control, condition, errors = viewer
    def tensor(identifier, step, values, **extra):
        payload = json.dumps({'shape': [1, 2], 'samples': [values]}).encode()
        control['assets'][identifier] = payload
        control['artifacts'][identifier] = {
            'role': 'sample', 'modality': 'tensor', 'media_type': 'application/json', 'name': 'g',
            'bytes': len(payload), 'shape': [1, 2],
            'provenance': {'step': step, 'name': 'g', **extra}}
    tensor('numbers-10', 10, [1., 2.], sample_sequence=1)
    tensor('numbers-20', 20, [3., 4.], sample_sequence=2)
    # The final sample shares the last step; it is the newest version of it.
    tensor('final-sample', 20, [5., 6.], final=True)
    login(page)
    items = page.locator('#artifact-items li')
    items.first.wait_for()
    assert items.count() == 1 and items.get_attribute('data-modality') == 'tensor'
    assert page.locator('#artifact-items img').count() == 0
    card = page.locator('#artifact-items li[data-sample="g"]')
    details = card.locator('span').first
    assert 'Final sample · raw generator output (JSON numbers) · Step 20' in details.inner_text()
    assert 'Shape 1 × 2' in details.inner_text()
    assert 'saved when the run finished' in card.locator('.sample-note').inner_text()
    card.get_by_role('button', name='Preview numbers').click()
    card.locator('.numeric-preview').filter(has_text='5, 6').wait_for()
    # Earlier versions are the periodic previews, named for what they are.
    card.locator('input[type="range"]').focus()
    page.keyboard.press('Home')
    card.locator('.sample-position').filter(has_text='Version 1 of 3 · step 10').wait_for()
    assert 'Raw generator output (JSON numbers) · Step 10' in details.inner_text()
    note = card.locator('.sample-note').inner_text()
    assert 'no picture to draw from it' in note and '"Preview numbers" shows the first values' in note
    card.get_by_role('button', name='Preview numbers').click()
    card.locator('.numeric-preview').filter(has_text='1, 2').wait_for()


def test_sample_slider_follows_latest_and_holds_an_earlier_pick(viewer):
    """Live samples follow latest and let a drag through earlier samples continue."""
    from hypergan.image_grids import encode_png
    page, control, condition, errors = viewer
    def image(step, name='g'):
        identifier = f'{name}-{step}'
        control['assets'][identifier] = encode_png(bytes([step, 0, 0]), 1, 1, 3, {'step': step})
        control['artifacts'][identifier] = {
            'role': 'sample', 'modality': 'image', 'media_type': 'image/png', 'name': name,
            'bytes': len(control['assets'][identifier]), 'width': 1, 'height': 1,
            'provenance': {'step': step, 'sample_sequence': step // 10, 'name': name}}
    def published():
        with condition:
            control['artifact_revision'] += 1
            condition.notify_all()
    for step in (10, 20, 30):
        image(step)
    image(30, 'x')
    login(page)
    generated = page.locator('#artifact-items li[data-sample="g"][data-modality="image"]')
    position = generated.locator('.sample-position')
    slider = generated.locator('input[type="range"]')
    position.filter(has_text='Version 3 of 3 \u00b7 step 30 \u00b7 latest').wait_for()
    # Showing the latest: a new sample advances to it and the range grows.
    image(40)
    published()
    position.filter(has_text='Version 4 of 4 \u00b7 step 40 \u00b7 latest').wait_for()
    generated.locator('img[src$="/artifacts/g-40"]').wait_for()
    assert slider.get_attribute('max') == '3'
    # Hold the thumb on an earlier sample while the live stream updates both cards.
    slider.scroll_into_view_if_needed()
    track = slider.bounding_box()
    y = track['y'] + track['height'] / 2
    page.mouse.move(track['x'] + track['width'] - 2, y)
    page.mouse.down()
    page.mouse.move(track['x'] + track['width'] / 3, y)
    position.filter(has_text='Version 2 of 4 \u00b7 step 20').wait_for()
    track = slider.bounding_box()
    # Slider positions shift when the oldest sample ages out and newer ones
    # arrive. The viewer holds the sample that was picked, not that position.
    control['artifacts'].pop('g-10')
    image(50)
    image(60)
    image(70, 'x')
    published()
    position.filter(has_text='Version 1 of 5 · step 20').wait_for()
    generated.locator('img[src$="/artifacts/g-20"]').wait_for()
    assert (slider.get_attribute('min'), slider.get_attribute('max')) == ('0', '4')
    assert slider.evaluate('el => document.activeElement === el')
    page.mouse.move(track['x'] + track['width'] / 2, y)
    page.mouse.up()
    position.filter(has_text='Version 3 of 5 · step 40').wait_for()
    page.keyboard.press('ArrowLeft')
    position.filter(has_text='Version 2 of 5 · step 30').wait_for()
    # Latest resumes following, so the next sample advances the slider again.
    generated.get_by_role('button', name='Latest').click()
    position.filter(has_text='Version 5 of 5 · step 60 · latest').wait_for()
    image(70)
    published()
    position.filter(has_text='Version 6 of 6 · step 70 · latest').wait_for()
    generated.locator('img[src$="/artifacts/g-70"]').wait_for()
    assert not errors


def test_sample_slider_keeps_a_picture_on_screen_while_the_next_loads(viewer):
    """Scrubbing never blanks the card: the shown picture stays until the next is decoded."""
    from hypergan.image_grids import encode_png
    page, control, condition, errors = viewer
    for step in range(10, 130, 10):
        identifier = f'g-{step}'
        control['assets'][identifier] = encode_png(bytes([step, 0, 0]), 1, 1, 3, {'step': step})
        control['artifacts'][identifier] = {
            'role': 'sample', 'modality': 'image', 'media_type': 'image/png', 'name': 'g',
            'bytes': len(control['assets'][identifier]), 'width': 1, 'height': 1,
            'provenance': {'step': step, 'sample_sequence': step // 10, 'name': 'g'}}
    # The oldest picture is slow to arrive and is not a neighbour of the latest.
    control['asset_delay'] = {'g-10': 1.0}
    login(page)
    generated = page.locator('#artifact-items li[data-sample="g"][data-modality="image"]')
    generated.locator('img[src$="/artifacts/g-120"]').wait_for()
    # Neighbours of the slider position are fetched ahead.
    page.wait_for_function("() => performance.getEntriesByType('resource')"
                           ".some(e => e.name.endsWith('/artifacts/g-80'))")
    assert not any(path.endswith('/artifacts/g-10') for path in control['paths'])
    page.evaluate("""() => {
        const body = document.querySelector('li[data-sample="g"] .sample-body');
        window.blanked = false;
        new MutationObserver(() => {
            if (!body.querySelector('img.image-grid')) window.blanked = true;
        }).observe(body, {childList: true, subtree: true});
    }""")
    slider = generated.locator('input[type="range"]')
    slider.focus()
    page.keyboard.press('Home')
    generated.locator('.sample-position').filter(has_text='Version 1 of 12 · step 10').wait_for()
    # Still loading: the previous picture stays and the card says it is busy.
    assert generated.locator('.sample-body').get_attribute('aria-busy') == 'true'
    assert generated.locator('img.image-grid').get_attribute('src').endswith('/artifacts/g-120')
    generated.locator('img[src$="/artifacts/g-10"]').wait_for()
    assert generated.locator('.sample-body').get_attribute('aria-busy') is None
    # Prefetched neighbours swap in at once; the card never went without a picture.
    page.keyboard.press('ArrowRight')
    generated.locator('img[src$="/artifacts/g-20"]').wait_for()
    assert page.evaluate('window.blanked') is False
    assert generated.locator('img.image-grid').count() == 1
    assert not errors


def test_headline_stats_report_throughput_training_time_and_samples(viewer):
    page,control,condition,errors=viewer
    control['run_extra'] = {'estimated_training_flops': 1_234_567_890_123_456_789}
    login(page)
    assert page.locator('#training-flops').inner_text() == '1.23 EFLOPs'
    assert 'Across all ranks and attempts' in page.locator('#training-flops').get_attribute('title')
    control['run_extra'] = {}

    assert page.locator('#steps-per-second').inner_text()=='12.5'
    assert page.locator('#training-time').inner_text()=='1h 23m'
    assert page.locator('#samples-seen').inner_text()=='64'
    assert page.locator('#samples-batch').inner_text()=='32 per completed update'
    # A run that publishes no progress yet reads as unknown, never as zero.
    control['progress']=False
    page.reload()
    page.locator('#stream-position[data-projection="2"]').wait_for()
    assert [page.locator(f'#{tile}').inner_text() for tile in
            ('steps-per-second','training-time','samples-seen','training-flops')]==['—','—','—','—']
    assert page.locator('#samples-batch').inner_text()=='Updates × global batch'
    assert not errors


def model_document(metrics=METRICS):
    from hypergan.config import resolve_config
    from hypergan.model_description import describe_run
    config = resolve_config({})
    rows = [{'id': f'n{i}', 'op': op, 'category': category, 'line': i + 2, 'out': {'out': ['B', 64]},
             'params': params, 'trainable_params': params, 'trainable': True}
            for i, (op, category, params) in enumerate([('linear', 'core', 320), ('leaky_relu', 'activation', 0)])]
    recorded = {'config_sha256': 'e' * 64, 'origin': 'recorded', 'components': {'generator': {
        'status': 'built', 'parameters': {'total': 320, 'trainable': 320, 'frozen': 0},
        'subgraphs': [{'module_path': 'network', 'node_count': 2, 'nodes': rows}]}}}
    model = describe_run({'config': config, 'config_sha256': 'e' * 64, 'run_id': RUN},
                         recorded=recorded, catalog={'metrics': dict.fromkeys(metrics, {})})
    return model


def test_inline_model_section_shows_formulation_losses_networks_and_plots_a_loss(viewer):
    page, control, condition, errors = viewer
    control['catalog'] = {
        **METRICS,
        'fid50k': {
            'label': 'FID 50k',
            'kind': 'scalar',
            'scope': 'snapshot',
            'definition_hash': DEFINITION,
            'specification': {'trigger': 'interval', 'every_steps': 5000},
        },
    }
    control['model'] = model_document(METRICS)
    login(page)

    # Tabs and duplicate "← All Runs" nav are gone; inline section jump bar is present.
    assert page.locator('nav.tabs, #tab-metrics, #tab-model, .nav-all-runs').count() == 0
    assert page.get_by_text('← All Runs').count() == 0
    for href in ('#learning-curves', '#evaluations', '#artifacts', '#model-section'):
        assert page.locator(f'#section-nav a[href="{href}"]').is_visible()

    # Inline model section loads eagerly on initial render without clicking any tab.
    page.locator('.model-network').first.wait_for()
    assert page.locator('#evaluations').is_visible()
    assert page.locator('#artifacts').is_visible()
    assert page.locator('#model-section').is_visible()

    # Evaluations, Samples & artifacts, and Model & configuration span full workspace width.
    catalog_box = page.locator('.catalog').bounding_box()
    charts_box = page.locator('#charts').bounding_box()
    min_full_width = catalog_box['width'] + charts_box['width'] * 0.9
    for section_sel in ('#evaluations', '#artifacts', '#model-section'):
        section_box = page.locator(section_sel).bounding_box()
        assert section_box['width'] > min_full_width

    text = page.locator('#model-content').inner_text()
    for expected in ('ParticleGAN', 'Discriminator (critic)', 'critic_regularizer', 'adversarial_g',
                     'hypergan/networks/reference.hndl', 'gaussian_grid'):
        assert expected in text
    generator = page.locator('.model-network').first
    # Combined inline HNDL + shape + parameter viewer is open immediately without clicking expand.
    assert generator.locator('details.model-layers, details.model-source').count() == 0
    viewer_el = generator.locator('.hndl-viewer')
    assert viewer_el.is_visible()
    assert 'linear(64)' in viewer_el.inner_text()
    assert '[B, 64]' in viewer_el.inner_text()
    assert '320' in viewer_el.inner_text()
    # Table mode remains accessible inline via the viewer's mode switcher.
    viewer_el.locator('.hndl-seg-btn[data-view-mode="table"]').click()
    assert viewer_el.locator('tbody tr').count() >= 2
    assert '[B, 64]' in viewer_el.locator('tbody').inner_text()
    # The discriminator has no recorded detail and says why alongside its inline HNDL source.
    disc_card = page.locator('.model-network').nth(1)
    assert 'Layer detail unavailable' in disc_card.inner_text()
    assert 'linear(64)' in disc_card.locator('.hndl-viewer').inner_text()
    # A loss row plots its series in Learning curves; a series outside the catalog is plain text.
    assert page.locator('.model-table code', has_text='loss/d_adversarial').count() == 1
    page.locator('input[value="loss/gradient_penalty"]').uncheck()
    assert not page.locator('input[value="loss/gradient_penalty"]').is_checked()
    page.locator('.model-table button', has_text='loss/gradient_penalty').click()
    assert page.locator('input[value="loss/gradient_penalty"]').is_checked()
    page.wait_for_function("document.querySelector('.chart-canvas canvas').getBoundingClientRect().width > 200")
    assert not errors


def test_model_section_plots_a_loss_when_the_view_already_holds_eight_series(viewer):
    page, control, condition, errors = viewer
    extra = [
        'loss/prior_regularizer',
        'critic/accuracy',
        'diversity/generated_rms',
        'diversity/ratio',
        'diversity/pooled4_ratio',
        'throughput/steps_per_second',
        'loss/d_adversarial',
    ]
    control['catalog'] = {**METRICS, **{metric: metric for metric in extra}}
    control['model'] = model_document(control['catalog'])
    login(page)
    # Default selection holds 4 core metrics and excludes throughput.
    assert page.locator('#metric-count').text_content() == '4 / 8'
    assert page.locator('#metric-list input:checked').count() == 4
    for default_id in ('loss/g_total', 'loss/d_total', 'critic/accuracy', 'diversity/ratio'):
        assert page.locator(f'input[value="{default_id}"]').is_checked()
    assert not page.locator('input[value="throughput/steps_per_second"]').is_checked()

    # Fill remaining 4 slots (2 in Core + 2 inside Diversity group) to reach 8 / 8.
    page.locator('input[value="loss/gradient_penalty"]').check()
    page.locator('input[value="loss/prior_regularizer"]').check()
    diversity_group = page.locator('details.metric-group[data-group="diversity"]')
    assert not diversity_group.evaluate('el => el.open')
    diversity_group.locator('summary').click()
    assert diversity_group.evaluate('el => el.open')
    page.locator('input[value="diversity/generated_rms"]').check()
    page.locator('input[value="diversity/pooled4_ratio"]').check()
    assert page.locator('#metric-count').text_content() == '8 / 8'
    assert page.locator('#metric-list input:checked').count() == 8

    btn = page.locator('.model-table button', has_text='loss/d_adversarial')
    btn.wait_for()
    btn.click()
    assert page.locator('#learning-curves').is_visible()
    assert page.locator('input[value="loss/d_adversarial"]').is_checked()
    assert not page.locator('input[value="loss/g_total"]').is_checked()
    assert page.locator('#metric-count').text_content() == '8 / 8'
    assert page.locator('#metric-list input:checked').count() == 8
    # The notice says what was replaced and outlives the view reload.
    notice = page.locator('#notice', has_text='in place of loss/g_total')
    notice.wait_for()
    page.wait_for_function("document.querySelector('#coverage').textContent === 'History loaded'")
    assert any('d_adversarial' in p for p in control['paths'] if '/bootstrap' in p)
    assert notice.is_visible()
    assert not errors


def test_metrics_rail_grouped_bounded_search_count_and_chart_remove(viewer):
    page, control, condition, errors = viewer
    catalog = {
        **METRICS,
        'loss/prior_regularizer': 'G prior regularizer',
        'critic/accuracy': 'Critic ranking accuracy',
        'critic/margin': 'Critic score margin',
        'diversity/ratio': 'Generated/real diversity',
        'loss/objectives/l1': 'L1 reconstruction',
        'loss/d_adversarial': 'D adversarial',
        'loss/g_adversarial': 'G adversarial',
        'loss/d_real': 'D real loss',
        'loss/d_fake': 'D fake loss',
        'loss/critics/main/d_total': 'Main critic D total',
        'loss/critics/main/d_adversarial': 'Main critic adversarial',
        'loss/critics/patch/d_total': 'Patch critic D total',
        'loss/critics/patch/gradient_penalty': 'Patch critic GP',
        'critic/main/margin': 'Main critic margin',
        'critic/patch/margin': 'Patch critic margin',
        'grad_norm/generator': 'Generator grad norm',
        'grad_norm/critic': 'Critic grad norm',
        'grad_norm/prior': 'Prior grad norm',
        'gradients/g_clip_ratio': 'G clip ratio',
        'health/nan_count': 'NaN count',
        'prior/sigma': 'Prior sigma',
        'diversity/generated_rms': 'Generated RMS',
        'diversity/reference_rms': 'Reference RMS',
        'diversity/pooled4_ratio': 'Pooled4 diversity ratio',
        'diversity/pooled4_generated_rms': 'Pooled4 generated RMS',
        'timing/step_ms': 'Step time (ms)',
        'timing/data_ms': 'Data time (ms)',
        'timing/forward_ms': 'Forward time (ms)',
        'throughput/steps_per_second': 'Steps per second',
        'optimizer/lr_g': 'Generator LR',
        'progress/epoch': 'Epoch',
    }
    assert len(catalog) >= 30
    control['catalog'] = catalog
    login(page)

    # Core is open at top; all secondary <details class="metric-group"> groups start collapsed.
    assert page.locator('.metric-group-core').is_visible()
    assert page.locator('.metric-group-core .metric-option').count() == 8
    groups = page.locator('#metric-list details.metric-group')
    assert groups.count() == 5
    assert groups.evaluate_all('els => els.every(el => !el.open)')

    # Desktop catalog rail and metric list stay bounded in height.
    catalog_box = page.locator('.catalog').bounding_box()
    list_box = page.locator('#metric-list').bounding_box()
    assert catalog_box['height'] < 900
    assert list_box['height'] < 900

    # Metric count starts at 4 / 8 and updates when toggling a metric.
    assert page.locator('#metric-count').text_content() == '4 / 8'
    assert page.locator('.chart-card').count() == 4
    page.locator('input[value="loss/gradient_penalty"]').check()
    assert page.locator('#metric-count').text_content() == '5 / 8'
    page.locator('.chart-card').nth(4).wait_for()
    assert page.locator('.chart-card').count() == 5

    # Searching auto-expands matching groups and hides empty groups.
    search = page.get_by_label('Search metrics')
    search.fill('grad_norm')
    visible_groups = page.locator('#metric-list details.metric-group')
    assert visible_groups.count() == 1
    assert visible_groups.first.get_attribute('data-group') == 'diagnostics'
    assert visible_groups.first.evaluate('el => el.open') is True
    assert page.locator('.metric-group-core').count() == 0
    assert page.locator('.metric-option').count() == 3

    search.fill('critics')
    assert visible_groups.count() == 1
    assert visible_groups.first.get_attribute('data-group') == 'per_critic'
    assert visible_groups.first.evaluate('el => el.open') is True
    assert page.locator('.metric-option').count() == 4

    search.fill('')
    assert page.locator('.metric-group-core').is_visible()
    assert page.locator('#metric-list details.metric-group').count() == 5
    assert page.locator('#metric-list details.metric-group').evaluate_all('els => els.every(el => !el.open)')

    # Clicking .chart-remove removes that chart card cleanly and updates selection/count.
    remove_btn = page.locator('.chart-remove[aria-label="Remove D gradient penalty contribution"]')
    remove_btn.click()
    assert page.locator('#metric-count').text_content() == '4 / 8'
    assert page.locator('.chart-card').count() == 4
    assert not page.locator('input[value="loss/gradient_penalty"]').is_checked()
    assert not errors


def test_model_overview_dataflow_networks_and_layer_args_toggle(viewer):
    from hypergan.config import resolve_config
    from hypergan.model_description import describe_run
    page, control, condition, errors = viewer

    config = resolve_config({})
    config['name_map'] = {'generator': 'colorizer', 'discriminator': 'vision_critic'}
    model = describe_run(
        {'config': config, 'config_sha256': 'e' * 64, 'run_id': RUN},
        catalog={'metrics': dict.fromkeys(METRICS, {})},
    )

    # Build >16 nodes for generator (mix of key layers with args/explicit and 0-param glue nodes)
    gen_nodes = []
    for i in range(6):
        gen_nodes.append({
            'id': f'conv_{i}', 'op': 'conv', 'category': 'convolution', 'line': 10 + i * 3,
            'args': {'out_channels': 64 * (i + 1), 'kernel_size': [3, 3], 'stride': 1, 'padding': 1},
            'explicit': ['out_channels', 'kernel_size', 'stride'],
            'out': {'out': ['B', 64 * (i + 1), 32, 32]},
            'params': 18432, 'trainable_params': 18432, 'trainable': True,
        })
        gen_nodes.append({
            'id': f'act_{i}', 'op': 'leaky_relu', 'category': 'activation', 'line': 11 + i * 3,
            'args': {'negative_slope': 0.2}, 'explicit': ['negative_slope'],
            'out': {'out': ['B', 64 * (i + 1), 32, 32]},
            'params': 0, 'trainable_params': 0, 'trainable': True,
        })
        gen_nodes.append({
            'id': f'reshape_{i}', 'op': 'reshape', 'category': 'shape', 'line': 12 + i * 3,
            'args': {'shape': [-1, 64]}, 'explicit': ['shape'],
            'out': {'out': ['B', 64 * (i + 1), 32, 32]},
            'params': 0, 'trainable_params': 0, 'trainable': True,
        })
    # 18 nodes total: 6 key layers + 12 glue nodes.
    assert len(gen_nodes) == 18

    # Build <=16 nodes for discriminator including a frozen pretrained backbone + trainable head.
    disc_nodes = [
        {
            'id': 'backbone', 'op': 'pretrained', 'category': 'pretrained', 'line': 4,
            'args': {'model': 'dinov3_vits16', 'freeze': True}, 'explicit': ['model', 'freeze'],
            'out': {'out': ['B', 384, 16, 16]},
            'params': 21_600_000, 'trainable_params': 0, 'trainable': False,
        },
        {
            'id': 'head_conv', 'op': 'conv', 'category': 'convolution', 'line': 8,
            'args': {'out_channels': 128, 'kernel_size': [3, 3]}, 'explicit': ['out_channels', 'kernel_size'],
            'out': {'out': ['B', 128, 8, 8]},
            'params': 442_368, 'trainable_params': 442_368, 'trainable': True,
        },
        {
            'id': 'head_act', 'op': 'leaky_relu', 'category': 'activation', 'line': 9,
            'args': {'negative_slope': 0.2}, 'explicit': ['negative_slope'],
            'out': {'out': ['B', 128, 8, 8]},
            'params': 0, 'trainable_params': 0, 'trainable': True,
        },
        {
            'id': 'head_out', 'op': 'linear', 'category': 'core', 'line': 10,
            'args': {'out_features': 1}, 'explicit': ['out_features'],
            'out': {'out': ['B', 1]},
            'params': 129, 'trainable_params': 129, 'trainable': True,
        },
    ]

    model['networks'][0]['display_name'] = 'colorizer'
    model['networks'][0]['graph'] = {
        'status': 'built', 'origin': 'recorded',
        'parameters': {'total': 110_592, 'trainable': 110_592, 'frozen': 0},
        'subgraphs': [{'module_path': 'network', 'node_count': len(gen_nodes), 'nodes': gen_nodes}],
    }
    model['networks'][1]['display_name'] = 'vision_critic'
    model['networks'][1]['graph'] = {
        'status': 'built', 'origin': 'recorded',
        'parameters': {'total': 22_042_497, 'trainable': 442_497, 'frozen': 21_600_000},
        'subgraphs': [{'module_path': 'network', 'node_count': len(disc_nodes), 'nodes': disc_nodes}],
    }
    model['networks'].append({
        'name': 'reconstruction', 'display_name': 'reconstruction', 'role': 'alias',
        'reuse_of': 'generator', 'factory': 'reuse', 'optimizer_group': 'generator',
        'inputs': {'z': 'components.encoder'}, 'graph': {'status': 'unavailable', 'reason': 'shares weights'},
    })
    model['losses']['generator'].append({
        'id': 'l1_recon', 'kind': 'l1', 'weight': 5.0, 'metric': 'loss/objectives/l1_recon',
        'inputs': {'input': 'components.reconstruction', 'target': 'batch.real'},
        'detach': ['target'],
    })
    model['edges'].extend([
        {'from': 'components.generator', 'to': 'components.reconstruction', 'port': 'weights', 'path': 'reuse'},
        {'from': 'components.reconstruction', 'to': 'objective.l1_recon', 'port': 'input', 'path': 'components.reconstruction'},
        {'from': 'data', 'to': 'objective.l1_recon', 'port': 'target', 'path': 'batch.real', 'detached': True},
    ])

    control['model'] = model
    login(page)
    page.locator('#model-overview:not([hidden])').wait_for()
    page.locator('.model-network').first.wait_for()

    # Top #model-overview displays prior, network display names + params, and optimizer LR summary.
    overview_text = page.locator('#model-overview').inner_text()
    assert 'Prior' in overview_text
    assert 'colorizer' in overview_text
    assert 'vision_critic' in overview_text
    assert 'frozen' in overview_text
    assert 'LR' in overview_text
    assert 'Full model' in overview_text

    # #model-content shows Architecture & Dataflow and Networks first.
    headings = page.locator('#model-content > section.model-section > h2').all_text_contents()
    assert headings[:2] == ['Architecture & Dataflow', 'Networks']

    # Architecture & Dataflow renders reuse and objective edges (including detached marker).
    flow_text = page.locator('.model-flow').inner_text()
    assert 'colorizer' in flow_text
    assert 'vision_critic' in flow_text
    assert 'weights ← colorizer (reuse)' in flow_text
    assert 'l1_recon' in flow_text
    assert 'target ← batch.real · detached' in flow_text

    # Network cards display display_name, trainable/frozen param split, and op chips.
    gen_card = page.locator('#model-net-generator')
    assert 'colorizer' in gen_card.locator('h3').inner_text()
    assert '(generator)' in gen_card.locator('h3').inner_text()
    assert '100% trainable' in gen_card.locator('.model-param-meter').inner_text()
    assert '6× conv' in gen_card.locator('.model-op-chips').inner_text()

    disc_card = page.locator('#model-net-discriminator')
    assert 'vision_critic' in disc_card.locator('h3').inner_text()
    assert 'trainable' in disc_card.locator('.model-param-split').inner_text()
    assert 'frozen' in disc_card.locator('.model-param-split').inner_text()
    assert '1× pretrained (frozen)' in disc_card.locator('.model-op-chips').inner_text()

    # >16-node subgraph (unmapped synthetic lines -> inline Table default) shows explicit Args and Key layers toggle.
    gen_viewer = gen_card.locator('.hndl-viewer')
    assert gen_viewer.locator('.model-layers-count').text_content() == 'Showing 6 key layers of 18 nodes'
    toggle = gen_viewer.locator('.model-layers-toggle')
    assert toggle.text_content() == 'Show all 18 nodes'
    assert gen_viewer.locator('tbody tr:not(.model-group)').count() == 6
    assert 'ch=64, k=3, s=1' in gen_viewer.locator('.model-args').first.text_content()

    toggle.click()
    assert gen_viewer.locator('.model-layers-count').text_content() == 'Showing all 18 nodes'
    assert toggle.text_content() == 'Key layers only (6)'
    assert gen_viewer.locator('tbody tr:not(.model-group)').count() == 18

    toggle.click()
    assert gen_viewer.locator('tbody tr:not(.model-group)').count() == 6
    assert toggle.text_content() == 'Show all 18 nodes'

    # <=16-node subgraph shows all rows without a filter toggle when switching to Table mode.
    disc_viewer = disc_card.locator('.hndl-viewer')
    disc_viewer.locator('.hndl-seg-btn[data-view-mode="table"]').click()
    assert disc_viewer.locator('.model-layers-toggle').count() == 0
    assert disc_viewer.locator('tbody tr:not(.model-group)').count() == 4
    assert 'model=dinov3_vits16, freeze=true' in disc_viewer.locator('.model-args').first.text_content()
    assert not errors


def test_structured_loop_keeps_source_shapes_and_nested_navigation(viewer):
    from hypergan.config import resolve_config
    from hypergan.model_description import describe_run
    page, control, _condition, errors = viewer
    model = describe_run({'config': resolve_config({}), 'run_id': RUN})
    generator = model['networks'][0]
    generator['source'] = {
        'text': 'def refine(h):\n    return linear(h, 8)\n\nh = loop(refine, h, steps=${depth})\n',
        'parameters': {'depth': 3},
    }
    generator['graph'] = {
        'status': 'built', 'parameters': {'total': 72, 'trainable': 72, 'frozen': 0},
        'subgraphs': [
            {'module_path': 'network', 'nodes': [
                {'id': 'refine', 'op': 'loop', 'line': 4, 'params': 72,
                 'out': {'h': ['B', 8]}, 'args': {'steps': 3}}]},
            {'module_path': 'network.nodes.n_refine.body', 'nodes': [
                {'id': 'proj', 'op': 'linear', 'line': 2, 'params': 72, 'out': {'out': ['B', 8]}}]},
        ],
    }
    control['model'] = model
    login(page)
    card = page.locator('#model-net-generator')
    pane = card.locator('.hndl-viewer')
    card.locator('[data-op="loop"]').click()
    call = pane.locator('.hndl-row[data-line="4"]')
    assert '3 steps' in call.inner_text() and '[B, 8]' in call.inner_text()
    call.press('Enter')
    assert '100.0%' in pane.locator('.hndl-inspector').inner_text()
    pane.get_by_role('button', name='Loop body · line 2').click()
    assert pane.locator('.hndl-row[data-line="2"]').get_attribute('aria-expanded') == 'true'
    assert 'proj' in pane.locator('.hndl-inspector').inner_text()
    pane.get_by_role('button', name='Caller · line 4').click()
    assert call.get_attribute('aria-expanded') == 'true'
    pane.get_by_role('button', name='Table', exact=True).click()
    assert 'refine / proj' in pane.locator('tbody').inner_text()
    find = pane.get_by_role('searchbox')
    find.fill('PROJ')
    assert pane.locator('.is-current-match').get_attribute('data-line') == '2'
    find.fill('refine')
    assert pane.locator('.hndl-position').inner_text() == '1 of 2'
    find.press('Enter')
    assert pane.locator('.is-current-match').get_attribute('data-line') == '4'
    find.press('Shift+Enter')
    assert pane.locator('.is-current-match').get_attribute('data-line') == '1'
    find.fill('missing')
    assert pane.locator('.hndl-position').inner_text() == 'No matches'
    find.press('Escape')
    assert not find.input_value()
    page.evaluate("Object.defineProperty(navigator, 'clipboard', { value: undefined })")
    pane.get_by_role('button', name='Copy HNDL source').click()
    plain = pane.get_by_label('HNDL source for manual copy')
    assert plain.input_value() == generator['source']['text']
    assert plain.evaluate('el => el.selectionEnd - el.selectionStart === el.value.length')
    pane.get_by_role('button', name='Close manual copy').click()
    assert plain.is_hidden()
    page.set_viewport_size({'width': 390, 'height': 844})
    assert pane.evaluate('el => el.scrollWidth <= el.clientWidth')
    assert call.locator('code').evaluate('el => el.scrollWidth <= el.clientWidth')
    assert not errors


def test_combined_inline_hndl_viewer_shapes_params_modes_and_inspector(viewer):
    from hypergan.config import resolve_config
    from hypergan.model_description import describe_run
    page, control, _condition, errors = viewer

    config = resolve_config({})
    model = describe_run(
        {'config': config, 'config_sha256': 'e' * 64, 'run_id': RUN},
        catalog={'metrics': {key: {} for key in METRICS}},
    )

    # Rich HNDL source with comments, multi-line glue, frozen multi-line pretrained, loop, and nested ops.
    hndl_lines = [
        '# Feature critic with preprocessing, frozen backbone, and loop block',
        'c = constant(x, 3, 32, 32)',
        's = scale(x, 0.5)',
        'h = broadcast_add(s, c)',
        'f1, f2, f3 = pretrained(h, ${weights_path},',
        '    provider="resnet18",',
        '    layers=("l1", "l2", "l3"), trainable=False, name="resnet")',
        '',
        '# Trainable transformer bottleneck + head',
        't = reshape(f1, 16, 64)',
        'for _ in range(2):',
        '    t = transformer_block(t, 4, name="blk")',
        '    t = layer_norm(t, name="norm")',
        'h = conv(f1, 64, kernel_size=3, padding=1, name="head_conv")',
        'h = leaky_relu(h, 0.2)',
        'h = conv(h, 32, kernel_size=3, padding=1, name="head_conv2")',
        'h = leaky_relu(h, 0.2)',
        'h = conv(h, 16, kernel_size=3, padding=1, name="head_conv3")',
        'h = leaky_relu(h, 0.2)',
        'h = flatten(h)',
        'out = linear(h, 1, name="score")',
    ]
    nodes = [
        {'id': 'n0', 'op': 'constant', 'category': 'arithmetic', 'line': 2, 'in': {'x': ['B', 3, 32, 32]}, 'out': {'out': ['B', 3, 32, 32]}, 'params': 0, 'trainable_params': 0, 'trainable': True},
        {'id': 'n1', 'op': 'scale', 'category': 'arithmetic', 'line': 3, 'in': {'x': ['B', 3, 32, 32]}, 'out': {'out': ['B', 3, 32, 32]}, 'params': 0, 'trainable_params': 0, 'trainable': True},
        {'id': 'n2', 'op': 'broadcast_add', 'category': 'arithmetic', 'line': 4, 'in': {'a': ['B', 3, 32, 32]}, 'out': {'out': ['B', 3, 32, 32]}, 'params': 0, 'trainable_params': 0, 'trainable': True},
        {
            'id': 'resnet', 'op': 'pretrained', 'category': 'pretrained', 'line': 5,
            'args': {'provider': 'resnet18', 'layers': ['l1', 'l2', 'l3']},
            'explicit': ['provider', 'layers'],
            'in': {'x': ['B', 3, 32, 32]},
            'out': {'out0': ['B', 64, 16, 16], 'out1': ['B', 128, 8, 8], 'out2': ['B', 256, 4, 4]},
            'params': 11_689_512, 'trainable_params': 0, 'trainable': False,
        },
        {'id': 'n4', 'op': 'reshape', 'category': 'shape', 'line': 10, 'in': {'x': ['B', 64, 16, 16]}, 'out': {'out': ['B', 16, 64]}, 'params': 0, 'trainable_params': 0, 'trainable': True},
        {'id': 'blk0', 'op': 'transformer_block', 'category': 'sequence', 'line': 12, 'in': {'x': ['B', 16, 64]}, 'out': {'out': ['B', 16, 64]}, 'params': 100_000, 'trainable_params': 100_000, 'trainable': True},
        {'id': 'blk1', 'op': 'transformer_block', 'category': 'sequence', 'line': 12, 'in': {'x': ['B', 16, 64]}, 'out': {'out': ['B', 16, 64]}, 'params': 100_000, 'trainable_params': 100_000, 'trainable': True},
        {'id': 'norm0', 'op': 'layer_norm', 'category': 'normalization', 'line': 13, 'in': {'x': ['B', 16, 64]}, 'out': {'out': ['B', 16, 64]}, 'params': 128, 'trainable_params': 128, 'trainable': True},
        {'id': 'norm1', 'op': 'layer_norm', 'category': 'normalization', 'line': 13, 'in': {'x': ['B', 16, 64]}, 'out': {'out': ['B', 16, 64]}, 'params': 128, 'trainable_params': 128, 'trainable': True},
        {'id': 'head_conv', 'op': 'conv', 'category': 'convolution', 'line': 14, 'args': {'out_channels': 64, 'kernel_size': [3, 3]}, 'explicit': ['out_channels', 'kernel_size'], 'in': {'x': ['B', 64, 16, 16]}, 'out': {'out': ['B', 64, 16, 16]}, 'params': 36_928, 'trainable_params': 36_928, 'trainable': True},
        {'id': 'n10', 'op': 'leaky_relu', 'category': 'activation', 'line': 15, 'in': {'x': ['B', 64, 16, 16]}, 'out': {'out': ['B', 64, 16, 16]}, 'params': 0, 'trainable_params': 0, 'trainable': True},
        {'id': 'head_conv2', 'op': 'conv', 'category': 'convolution', 'line': 16, 'in': {'x': ['B', 64, 16, 16]}, 'out': {'out': ['B', 32, 16, 16]}, 'params': 18_464, 'trainable_params': 18_464, 'trainable': True},
        {'id': 'n12', 'op': 'leaky_relu', 'category': 'activation', 'line': 17, 'in': {'x': ['B', 32, 16, 16]}, 'out': {'out': ['B', 32, 16, 16]}, 'params': 0, 'trainable_params': 0, 'trainable': True},
        {'id': 'head_conv3', 'op': 'conv', 'category': 'convolution', 'line': 18, 'in': {'x': ['B', 32, 16, 16]}, 'out': {'out': ['B', 16, 16, 16]}, 'params': 4_624, 'trainable_params': 4_624, 'trainable': True},
        {'id': 'n14', 'op': 'leaky_relu', 'category': 'activation', 'line': 19, 'in': {'x': ['B', 16, 16, 16]}, 'out': {'out': ['B', 16, 16, 16]}, 'params': 0, 'trainable_params': 0, 'trainable': True},
        {'id': 'n15', 'op': 'flatten', 'category': 'shape', 'line': 20, 'in': {'x': ['B', 16, 16, 16]}, 'out': {'out': ['B', 4096]}, 'params': 0, 'trainable_params': 0, 'trainable': True},
        {'id': 'score', 'op': 'linear', 'category': 'core', 'line': 21, 'in': {'x': ['B', 4096]}, 'out': {'out': ['B', 1]}, 'params': 4_097, 'trainable_params': 4_097, 'trainable': True},
    ]

    model['networks'][0]['source'] = {
        'kind': 'inline',
        'file': 'examples/networks/combined_test.hndl',
        'text': '\n'.join(hndl_lines) + '\n',
        'lines': len(hndl_lines),
        'sections': [{'line': 1, 'title': 'Feature critic'}, {'line': 9, 'title': 'Trainable transformer bottleneck + head'}],
        'parameters': {'weights_path': '…/resnet18.pth'},
    }
    model['networks'][0]['graph'] = {
        'status': 'built',
        'origin': 'recorded',
        'parameters': {'total': 11_953_881, 'trainable': 264_369, 'frozen': 11_689_512},
        'subgraphs': [{'module_path': 'network', 'node_count': len(nodes), 'nodes': nodes}],
    }
    control['model'] = model
    login(page)
    page.locator('#model-net-generator .hndl-viewer').wait_for()

    card = page.locator('#model-net-generator')
    viewer_el = card.locator('.hndl-viewer')
    scroll_box = viewer_el.locator('.hndl-code-scroll').bounding_box()
    # Bounded height so the inline viewer never takes over the screen.
    assert scroll_box['height'] <= 360

    # Multi-line pretrained distributes 3 output shapes across lines 5-7 + frozen indicator.
    assert '[B, 64, 16, 16]' in viewer_el.locator('.hndl-row[data-line="5"]').inner_text()
    assert '11.69M' in viewer_el.locator('.hndl-row[data-line="5"]').inner_text()
    assert '[B, 128, 8, 8]' in viewer_el.locator('.hndl-row[data-line="6"]').inner_text()
    assert 'frozen' in viewer_el.locator('.hndl-row[data-line="6"]').inner_text().lower()
    assert '[B, 256, 4, 4]' in viewer_el.locator('.hndl-row[data-line="7"]').inner_text()

    # Loop-unrolled line 12 shows ×2 badge and summed 200K params.
    loop_row = viewer_el.locator('.hndl-row[data-line="12"]')
    assert '×2' in loop_row.inner_text()
    assert '200K' in loop_row.inner_text()

    # Clicking line 12 opens the inline inspector with both loop instances and dismisses cleanly.
    loop_row.click()
    inspector = viewer_el.locator('.hndl-inspector')
    assert inspector.is_visible()
    assert 'blk0' in inspector.inner_text()
    assert 'blk1' in inspector.inner_text()
    inspector.locator('.hndl-inspector-close').click()
    assert inspector.count() == 0

    # Clicking an op-summary chip highlights matching rows and dims others; clicking again clears.
    pretrained_chip = card.locator('.model-op-chip-btn[data-op="pretrained"]')
    pretrained_chip.click()
    assert pretrained_chip.get_attribute('aria-pressed') == 'true'
    assert viewer_el.locator('.hndl-row[data-line="5"].is-op-match').count() == 1
    assert viewer_el.locator('.hndl-row[data-line="14"].is-op-dim').count() == 1
    pretrained_chip.click()
    assert viewer_el.locator('.hndl-row.is-op-match').count() == 0

    # Key ops mode folds the multi-line preprocessing block and lets users expand it inline.
    viewer_el.locator('.hndl-seg-btn[data-view-mode="key"]').click()
    folds = viewer_el.locator('.hndl-fold-row')
    assert folds.count() >= 1
    folds.first.click()
    assert viewer_el.locator('.hndl-row[data-line="2"]').count() == 1

    # Expand / Compact height toggle grows the viewport and collapses it back.
    viewer_el.locator('.hndl-seg-btn[data-view-mode="all"]').click()
    expand_btn = viewer_el.locator('.hndl-tool-btn', has_text='Expand')
    assert expand_btn.is_visible()
    expand_btn.click()
    assert viewer_el.locator('.hndl-code-scroll').bounding_box()['height'] > scroll_box['height']
    viewer_el.locator('.hndl-tool-btn', has_text='Compact').click()
    assert viewer_el.locator('.hndl-code-scroll').bounding_box()['height'] <= 360

    # Source variables footer renders cleanly.
    assert 'resnet18.pth' in viewer_el.locator('.hndl-source-params').inner_text()
    assert not errors


def test_model_section_missing_configuration_and_hash_deeplink(viewer):
    page, control, condition, errors = viewer
    login(page)
    page.locator('#model-status', has_text='No model configuration is recorded').wait_for()
    assert page.locator('#model-content').inner_text() == ''
    assert page.locator('.chart-canvas canvas').count() == 3

    # Navigating directly to /runs/{id}#model scrolls/targets #model-section without JS errors.
    control['model'] = model_document()
    origin = page.url.split('#')[0].split('?')[0].rstrip('/')
    page.goto(f'{origin}/runs/{RUN}#model')
    page.locator('#stream-position[data-projection="2"]').wait_for()
    page.locator('.model-network').first.wait_for()
    assert page.evaluate('location.hash') == '#model'
    page.wait_for_function("""() => {
      const top = document.getElementById('model-section').getBoundingClientRect().top;
      return window.scrollY > 0 && top < window.innerHeight * 0.6;
    }""")
    assert not errors


def test_summary_grid_5x2_active_gated_throughput_header_pills_and_health_alerts(viewer):
    page, control, condition, errors = viewer
    page.set_viewport_size({'width': 1280, 'height': 900})
    control['run_extra'] = {
        'active': True,
        'running': True,
        'global_batch_size': 256,
        'local_batch_size': 128,
        'batch_label': 'Batch 256',
        'batch_detail': '128 / GPU',
        'steps_per_second': 1.5,
        'samples_per_second': 384.0,
        'step_multiplier': 2,
        'aggregate_steps': 4,
        'aggregate_total_steps': 200,
        'aggregate_steps_per_second': 3.0,
        'aggregate_last_durable_step': 2,
        'eta_seconds': 65.0,
        'samples_seen': 512,
        'best_fid': 14.25,
        'best_step': 2,
        'latest_fid': 15.80,
        'topology': {
            'device_kind': 'cuda',
            'world_size': 2,
            'nodes': 1,
            'ranks_per_node': 2,
            'gpu_count': 2,
            'gpu_name': 'RTX A6000',
            'label': '2 GPUs',
            'detail': '2× RTX A6000',
        },
        'metric_consistency': {
            'status': 'caught_up',
            'committed_step': 2,
        },
        'health_alerts': ['Evaluator shares cuda:0 with active training rank 0 (VRAM contention risk)'],
    }
    login(page)

    # 10 summary cards arranged in 2 balanced rows of 5 on 1280x900 desktop.
    cards = page.locator('.stats article')
    assert cards.count() == 10
    tops = cards.evaluate_all('els => els.map(el => Math.round(el.getBoundingClientRect().top))')
    assert len(set(tops[:5])) == 1
    assert len(set(tops[5:])) == 1
    assert tops[5] > tops[0]

    assert page.locator('#run-topology-pill').is_visible()
    assert page.locator('#run-topology-pill').inner_text() == '2 GPUs · 2× RTX A6000'
    assert page.locator('#run-batch-pill').is_visible()
    assert page.locator('#run-batch-pill').inner_text() == 'Batch 256 · 128 / GPU'
    # One complete D/G update is one global training step on every rank.
    assert page.locator('#step').inner_text() == '2'
    assert page.locator('#total-steps').inner_text() == 'of 100 steps (2%) · ETA 1m 05s'
    assert page.locator('#steps-per-second').inner_text() == '1.5'
    assert page.locator('#steps-rate-note').inner_text() == 'Completed global training updates/s'
    assert page.locator('#samples-per-second').inner_text() == '384.0'
    assert page.locator('#samples-rate-note').inner_text() == 'Steps/s × global batch 256'
    assert page.locator('#durable').inner_text() == '1'
    assert page.locator('#durable-note').inner_text() == 'Last saved training step'
    assert page.locator('#metric-consistency').inner_text() == 'Metrics committed through step 2 · view caught up'
    assert page.locator('#batch-size').inner_text() == '256'
    assert page.locator('#batch-topology').inner_text() == '2 GPUs · 2× RTX A6000 · 128 / GPU'
    assert page.locator('#best-fid').inner_text() == '14.25'
    assert 'Step 2' in page.locator('#fid-detail').inner_text()
    assert 'Latest 15.80' in page.locator('#fid-detail').inner_text()
    for action_id in ('#action-sample', '#action-checkpoint', '#action-stop'):
        assert page.locator(action_id).is_visible()

    # A live metric frame at global step 3 advances the summary from 2 to 3.
    with condition:
        control['step'] = 3
        condition.notify_all()
    page.locator('#step', has_text='3').wait_for()
    assert page.locator('#total-steps').inner_text() == 'of 100 steps (3%) · ETA 1m 05s'

    assert page.locator('#health-alerts').is_visible()
    assert 'Evaluator shares cuda:0' in page.locator('#health-alerts-list').inner_text()
    page.locator('#dismiss-health-alerts').click()
    assert page.locator('#health-alerts').is_hidden()

    # Transition to stopped/inactive with historical throughput values retained.
    control['status'] = 'stopped'
    control['run_extra'].update(active=False, running=False)
    page.locator('#reconnect').click()
    page.locator('#run-status[data-status="stopped"]').wait_for()
    assert page.locator('#step').inner_text() == '3'
    assert page.locator('#total-steps').inner_text() == 'of 100 configured steps (3%)'
    assert page.locator('#steps-per-second').inner_text() == '—'
    assert page.locator('#samples-per-second').inner_text() == '—'
    assert page.locator('#steps-rate-note').inner_text() == 'Last: 1.5 steps/s'
    assert page.locator('#samples-rate-note').inner_text() == 'Last: 384.0 samples/s'
    for action_id in ('#action-sample', '#action-checkpoint', '#action-stop'):
        assert page.locator(action_id).is_hidden()
    assert not errors


@pytest.mark.parametrize('world_size', [2, 8])
def test_preview_fid_and_checkpoint_source_steps_match_multi_rank_progress(viewer, world_size):
    from hypergan.image_grids import encode_png
    page, control, condition, errors = viewer
    control['step'] = 250
    control['run_extra'] = {
        'topology': {'device_kind': 'cuda', 'world_size': world_size, 'gpu_count': world_size},
        'total_steps': 1000,
        'last_durable_step': 250,
        'preview_every': 250,
        'best_fid': 14.25,
        'best_step': 250,
        'steps_per_second': 2.0,
        'global_batch_size': 256,
        # A cached response from the older viewer must not change the unit.
        'step_multiplier': world_size,
        'aggregate_steps': 250 * world_size,
        'aggregate_total_steps': 1000 * world_size,
        'aggregate_last_durable_step': 250 * world_size,
        'aggregate_steps_per_second': 2.0 * world_size,
    }
    for step in (125, 250):
        identifier = f'g-{step}'
        image = encode_png(bytes([0, 255, 0]), 1, 1, 3, {'step': step})
        control['assets'][identifier] = image
        control['artifacts'][identifier] = {
            'role': 'sample', 'modality': 'image', 'media_type': 'image/png',
            'name': 'g', 'bytes': len(image), 'width': 1, 'height': 1,
            'provenance': {'step': step, 'sample_sequence': step // 125},
        }
    login(page, projection=250)
    assert page.locator('#step').inner_text() == '250'
    assert page.locator('#total-steps').inner_text() == 'of 1,000 configured steps (25%)'
    assert page.locator('#steps-per-second').inner_text() == '2.0'
    assert page.locator('#samples-per-second').inner_text() == '512.0'
    assert page.locator('#durable').inner_text() == '250'
    assert 'Step 250' in page.locator('#fid-detail').inner_text()
    sample = page.locator('#artifact-items li[data-sample="g"]')
    assert 'Step 250' in sample.locator(':scope > div').first.inner_text()
    assert 'step 250' in sample.locator('.sample-position').inner_text()
    sample.locator('input[type="range"]').fill('0')
    assert 'Step 125' in sample.locator(':scope > div').first.inner_text()
    assert page.locator('#step').inner_text() == '250'
    assert not errors


def test_two_click_confirm_stop_and_live_request_receipt_tracking(viewer):
    page, control, condition, errors = viewer
    control['requests'] = {'req-1': {'status': 'pending'}}
    control['stop_response'] = {
        'ok': True,
        'action': 'stop',
        'run_id': RUN,
        'request_id': 'req-1',
        'status': 'pending',
    }
    login(page)

    stop_btn = page.locator('#action-stop')
    cancel_btn = page.locator('#action-stop-cancel')
    assert stop_btn.is_visible() and stop_btn.inner_text() == 'Stop'
    assert cancel_btn.is_hidden()

    # First click arms without posting.
    stop_btn.click()
    assert control.get('posts', []) == []
    assert stop_btn.inner_text() == 'Confirm stop?'
    assert cancel_btn.is_visible()

    # Cancel disarms and resets to "Stop".
    cancel_btn.click()
    assert stop_btn.inner_text() == 'Stop'
    assert cancel_btn.is_hidden()
    assert control.get('posts', []) == []

    # Two clicks confirm, post /stop, poll /requests/req-1, and announce completion.
    stop_btn.click()
    assert stop_btn.inner_text() == 'Confirm stop?'
    stop_btn.click()
    page.locator('#notice', has_text='Stop requested at next update boundary').wait_for()
    assert control['posts'] == [f'/api/v1/runs/{RUN}/stop']

    deadline = time.monotonic() + 5
    while 'req-1' not in control.get('request_polls', []):
        assert time.monotonic() < deadline, 'Did not poll /requests/req-1'
        time.sleep(0.05)

    control['status'] = 'stopped'
    control['run_extra'] = {'active': False, 'running': False}
    control['requests']['req-1'] = {'status': 'completed', 'completed': True, 'step': 2}
    page.locator('#notice', has_text='Stop completed at step 2.').wait_for(timeout=5000)
    page.locator('#run-status[data-status="stopped"]').wait_for(timeout=5000)
    assert stop_btn.is_hidden()
    assert not errors


def test_samples_workbench_side_by_side_synced_sliders_pixel_toggle_and_lightbox(viewer):
    from hypergan.image_grids import encode_png
    page, control, condition, errors = viewer
    page.set_viewport_size({'width': 1280, 'height': 900})

    def image(identifier, name, step, pixel):
        control['assets'][identifier] = encode_png(pixel, 1, 1, 3, {'step': step})
        control['artifacts'][identifier] = {
            'role': 'sample',
            'modality': 'image',
            'media_type': 'image/png',
            'name': name,
            'bytes': len(control['assets'][identifier]),
            'width': 1,
            'height': 1,
            'provenance': {'step': step, 'sample_sequence': step // 10, 'name': name},
        }

    image('g-10', 'g', 10, bytes([255, 0, 0]))
    image('g-20', 'g', 20, bytes([0, 255, 0]))
    image('x-10', 'x', 10, bytes([0, 0, 255]))
    image('x-20', 'x', 20, bytes([255, 255, 0]))
    login(page)

    g_card = page.locator('#artifact-items li[data-sample="g"]')
    x_card = page.locator('#artifact-items li[data-sample="x"]')
    g_card.locator('img[src$="/artifacts/g-20"]').wait_for()
    x_card.locator('img[src$="/artifacts/x-20"]').wait_for()

    # Side-by-side layout on 1280x900 desktop (same top Y coordinate).
    g_box = g_card.bounding_box()
    x_box = x_card.bounding_box()
    assert abs(g_box['y'] - x_box['y']) <= 2
    assert x_box['x'] > g_box['x']

    # Dragging/stepping g's slider to step 10 syncs x's slider to step 10 when #sync-samples is checked.
    assert page.locator('#sync-samples').is_checked()
    g_slider = g_card.locator('input[type="range"]')
    x_slider = x_card.locator('input[type="range"]')
    g_slider.fill('0')
    g_card.locator('.sample-position').filter(has_text='Version 1 of 2 · step 10').wait_for()
    x_card.locator('.sample-position').filter(has_text='Version 1 of 2 · step 10').wait_for()
    assert x_slider.input_value() == '0'
    g_card.locator('img[src$="/artifacts/g-10"]').wait_for()
    x_card.locator('img[src$="/artifacts/x-10"]').wait_for()

    # Pixel rendering toggle switches between Pixels: Crisp and Pixels: Smooth.
    pixel_btn = page.locator('#toggle-pixelated')
    assert pixel_btn.inner_text() == 'Pixels: Crisp'
    assert pixel_btn.get_attribute('aria-pressed') == 'true'
    assert g_card.locator('img.image-grid').evaluate('el => getComputedStyle(el).imageRendering') == 'pixelated'
    pixel_btn.click()
    assert pixel_btn.inner_text() == 'Pixels: Smooth'
    assert pixel_btn.get_attribute('aria-pressed') == 'false'
    assert g_card.locator('img.image-grid').evaluate('el => getComputedStyle(el).imageRendering') == 'auto'
    pixel_btn.click()
    assert pixel_btn.inner_text() == 'Pixels: Crisp'

    # Clicking sample image opens <dialog id="sample-lightbox">; ArrowRight/ArrowLeft scrubs, Escape closes.
    g_card.locator('img.image-grid').click()
    lightbox = page.locator('#sample-lightbox')
    assert lightbox.is_visible()
    assert lightbox.evaluate('d => d.open') is True
    assert page.locator('#lightbox-name').inner_text() == 'g'
    assert 'Step 10' in page.locator('#lightbox-caption').inner_text()
    assert page.locator('#lightbox-image').get_attribute('src').endswith('/artifacts/g-10')

    page.keyboard.press('ArrowRight')
    page.locator('#lightbox-caption').filter(has_text='Step 20').wait_for()
    assert page.locator('#lightbox-image').get_attribute('src').endswith('/artifacts/g-20')

    page.keyboard.press('ArrowLeft')
    page.locator('#lightbox-caption').filter(has_text='Step 10').wait_for()
    assert page.locator('#lightbox-image').get_attribute('src').endswith('/artifacts/g-10')

    page.keyboard.press('Escape')
    assert lightbox.evaluate('d => d.open') is False
    assert not errors


def test_ideal_direction_and_nash_target_arrows_across_metrics_and_evaluations(viewer):
    page, control, condition, errors = viewer
    eval_proto = 'e' * 64
    eval_id = 'step-2-smval'
    stream_id = f'evaluation:{eval_id}'
    control['run_extra'] = {
        'config': {
            'name': 'Nash / eval ideal study',
            'recipe': {
                'critic_formulation': 'unified_v20',
                'loss': 'non_saturating',
                'rhbi_fibre_rel_blend': 0.5,
                't1c_weight': 1.0,
            },
        },
        'metric_ideals': {
            'loss/g_total': {'kind': 'target', 'target': 0.6931471805599453, 'display': '0.69', 'label': '→ 0.69', 'tooltip': 'Ideal target: 0.69 (ln 2 Nash equilibrium)'},
            'loss/d_total': {'kind': 'target', 'target': 1.0397207708399179, 'display': '1.04', 'label': '→ 1.04', 'tooltip': 'Ideal target: 1.04 (1.5 ln 2 Nash equilibrium (unified_v20))'},
            'loss/gradient_penalty': {'kind': 'lower', 'label': '↓', 'tooltip': 'Ideal: lower is better'},
            'critic/accuracy': {'kind': 'target', 'target': 0.5, 'display': '0.5', 'label': '→ 0.5', 'tooltip': 'Ideal target: 0.5 (50% chance-level Nash equilibrium)'},
            'diversity/ratio': {'kind': 'target', 'target': 1.0, 'display': '1', 'label': '→ 1', 'tooltip': 'Ideal target: 1 (Matches real sample spread)'},
            'sm_val/exact_step_match': {'kind': 'higher', 'label': '↑', 'tooltip': 'Ideal: higher is better'},
            'sm_val/click_l2': {'kind': 'lower', 'label': '↓', 'tooltip': 'Ideal: lower is better'},
        },
    }
    control['catalog'] = {
        'loss/g_total': {'label': 'Generator total', 'kind': 'scalar', 'scope': 'training', 'definition_hash': DEFINITION},
        'loss/d_total': {'label': 'Discriminator total', 'kind': 'scalar', 'scope': 'training', 'definition_hash': DEFINITION},
        'loss/gradient_penalty': {'label': 'D gradient penalty contribution', 'kind': 'scalar', 'scope': 'training', 'definition_hash': DEFINITION},
        'critic/accuracy': {'label': 'Critic ranking accuracy', 'kind': 'scalar', 'scope': 'training', 'definition_hash': DEFINITION},
        'diversity/ratio': {'label': 'Generated/real diversity', 'kind': 'scalar', 'scope': 'training', 'definition_hash': DEFINITION},
        'progress/samples_seen': {'label': 'Samples seen', 'kind': 'scalar', 'scope': 'training', 'definition_hash': DEFINITION},
        'sm_val/exact_step_match': {'label': 'Exact step match', 'kind': 'scalar', 'scope': 'snapshot', 'direction': 'maximize', 'definition_hash': DEFINITION},
        'sm_val/click_l2': {'label': 'Click L2', 'kind': 'scalar', 'scope': 'snapshot', 'direction': 'minimize', 'definition_hash': DEFINITION},
    }
    control['views_extra'] = {'streams': [{'stream_id': stream_id}]}
    control['eval_events'] = {
        stream_id: {
            'event': 'evaluation',
            'stream_id': stream_id,
            'stream_generation': eval_id,
            'evaluation_id': eval_id,
            'status': 'complete',
            'source_position_known': True,
            'step': 2,
            'seconds': 1.2,
            'attempt_id': 'attempt-1',
            'catalog': 'rev-1',
            'protocol_sha256': eval_proto,
            'metrics': {'sm_val/exact_step_match': 0.42, 'sm_val/click_l2': 0.11},
        },
    }
    login(page)

    # Headline summary cards show dynamic Nash targets + static ↑/↓ without altering values
    assert page.locator('#g-loss-ideal').inner_text() == '→ 0.69'
    assert 'ln 2 Nash equilibrium' in page.locator('#g-loss-ideal').get_attribute('title')
    assert page.locator('#d-loss-ideal').inner_text() == '→ 1.04'
    assert '1.5 ln 2' in page.locator('#d-loss-ideal').get_attribute('title')
    assert page.locator('#best-fid-ideal').inner_text() == '↓'
    assert page.locator('#g-loss').inner_text() == '0.5'
    assert page.locator('#d-loss').inner_text() == '-0.5'

    # Training chart cards show crisp ideal badges and neutral metrics get NO badge
    assert page.locator('.chart-card[data-metric="loss/g_total"] .metric-ideal').inner_text() == '→ 0.69'
    assert page.locator('.chart-card[data-metric="loss/d_total"] .metric-ideal').inner_text() == '→ 1.04'
    assert page.locator('.chart-card[data-metric="critic/accuracy"] .metric-ideal').inner_text() == '→ 0.5'
    assert page.locator('.chart-card[data-metric="diversity/ratio"] .metric-ideal').inner_text() == '→ 1'

    # Neutral counter in catalog has NO ideal badge
    progress_group = page.locator('details.metric-group[data-group="runtime"]')
    progress_group.locator('summary').click()
    samples_opt = page.locator('.metric-option', has=page.locator('input[value="progress/samples_seen"]'))
    assert samples_opt.locator('.metric-ideal').count() == 0

    # Snapshot evaluation cards display ↑ and ↓ on card header and Value column header
    exact_card = page.locator('li.evaluation-metric[data-metric="sm_val/exact_step_match"]')
    l2_card = page.locator('li.evaluation-metric[data-metric="sm_val/click_l2"]')
    exact_card.wait_for()
    assert exact_card.locator('.evaluation-card-title .metric-ideal').inner_text() == '↑'
    assert 'higher is better' in exact_card.locator('.evaluation-card-title .metric-ideal').get_attribute('title')
    assert l2_card.locator('.evaluation-card-title .metric-ideal').inner_text() == '↓'
    assert 'lower is better' in l2_card.locator('.evaluation-card-title .metric-ideal').get_attribute('title')

    exact_card.locator('details.evaluation-results summary').click()
    assert exact_card.locator('th .metric-ideal').inner_text() == '↑'

    # Light theme + symlog keep arrows and target lines error-free
    page.locator('#scale').select_option('symlog')
    page.get_by_role('button', name='Switch to light theme').click()
    assert page.locator('.chart-card[data-metric="loss/d_total"] .metric-ideal').inner_text() == '→ 1.04'
    assert not errors
