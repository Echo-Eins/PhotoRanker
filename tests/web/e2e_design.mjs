import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
const [port, url, shoot, output] = process.argv.slice(2);
const version = await (await fetch(`http://127.0.0.1:${port}/json/version`)).json();
const ws = new WebSocket(version.webSocketDebuggerUrl);
await new Promise((r) => ws.addEventListener('open', r));
let seq = 0;
const pending = new Map(), errors = [];
const networkErrors = [], requests = new Map();
ws.addEventListener('message', ({ data }) => {
  const m = JSON.parse(data);
  if (m.id) {
    const p = pending.get(m.id); pending.delete(m.id);
    if (m.error) p.reject(m.error); else p.resolve(m.result);
  } else if (m.method === 'Runtime.exceptionThrown') errors.push(m.params.exceptionDetails.exception?.description ?? m.params.exceptionDetails.text);
  if (m.method === 'Network.requestWillBeSent') requests.set(m.params.requestId, new URL(m.params.request.url).pathname);
  if (m.method === 'Network.loadingFailed') networkErrors.push({path:requests.get(m.params.requestId),error:m.params.errorText,canceled:m.params.canceled});
});
const send = (method, params = {}, sessionId) => new Promise((resolve, reject) => {
  pending.set(++seq, { resolve, reject }); ws.send(JSON.stringify({ id: seq, method, params, sessionId }));
});
const { targetId } = await send('Target.createTarget', { url: 'about:blank' });
const { sessionId } = await send('Target.attachToTarget', { targetId, flatten: true });
const page = (m, p) => send(m, p, sessionId);
const ev = async (expression) => {
  const r = await page('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails));
  return r.result.value;
};
const wait = async (q) => {
  for (let i = 0; i < 150; i++) {
    if (await ev(q)) return;
    await new Promise((r) => setTimeout(r, 100));
  }
  throw new Error(`timeout: ${q}\n${JSON.stringify(await ev(`({hash:location.hash,active:document.activeElement?.outerHTML?.slice(0,600),labelBefore:window.labelBefore,groups:window.__atlas?.layout()?.hubs.map(h=>({kind:h.kind,group:h.group,name:h.name}))})`))}`);
};
const key = async (code, key) => {
  await page('Input.dispatchKeyEvent', { type: 'keyDown', code, key });
  await page('Input.dispatchKeyEvent', { type: 'keyUp', code, key });
};
const click = async (selector) => {
  const p = await ev(`(() => {const e=document.querySelector(${JSON.stringify(selector)}); if(!e) throw new Error('missing: '+${JSON.stringify(selector)}); e.scrollIntoView({block:'nearest'}); const r=e.getBoundingClientRect();return {x:r.x+r.width/2,y:r.y+r.height/2};})()`);
  await page('Input.dispatchMouseEvent', { type: 'mousePressed', button: 'left', clickCount: 1, ...p });
  await page('Input.dispatchMouseEvent', { type: 'mouseReleased', button: 'left', clickCount: 1, ...p });
};
const route = async (hash, ready) => { await ev(`location.hash=${JSON.stringify(hash)}`); await wait(ready); };
const screenshot = async (name) => {
  await page('Page.bringToFront');
  const r = await page('Page.captureScreenshot', { format: 'png' });
  await fs.writeFile(`${output}/${name}.png`, Buffer.from(r.data, 'base64'));
};
try {
  await fs.mkdir(output, {recursive:true});
  await page('Runtime.enable'); await page('Page.enable'); await page('Network.enable');
  await page('Emulation.setDeviceMetricsOverride', {width:1440,height:960,deviceScaleFactor:1,mobile:false});
  await page('Page.navigate', {url}); await page('Page.bringToFront');
  await wait("document.querySelector('.shoot-card')");
  await ev(`document.querySelector('.library-controls input').value='ничего такого'; document.querySelector('.library-controls input').dispatchEvent(new Event('input'))`);
  assert.equal(await ev("document.querySelectorAll('.shoot-card').length"), 0);
  await ev(`document.querySelector('.library-controls input').value=''; document.querySelector('.library-controls input').dispatchEvent(new Event('input'))`);
  await wait("document.querySelector('.shoot-card')");
  await route(`#/s/${shoot}`, "document.querySelector('.cell')");
  await ev(`(async () => {window.st = await (await import('/static/ui/shoot.js')).loadShoot('${shoot}'); window.prefs=(await import('/static/ui/shell.js')).prefs; prefs.set('advance',false); window.paths=st.order().map(p=>p.path)})()`);
  // Настоящий клик: панель массовых действий должна быть доступна поверх сетки.
  await click('.cell'); await wait("!document.querySelector('.selection-bar').hidden");
  await click('.selection-bar [data-action=pick]');
  await wait("st.history.pending === 0 && st.byPath.get(st.focus).flag === 'pick'");
  await page('Emulation.setDeviceMetricsOverride', {width:1024,height:640,deviceScaleFactor:1,mobile:false});
  await wait("innerWidth === 1024 && document.querySelector('.selection-bar').offsetWidth < 1000");
  assert.equal(await ev(`[...document.querySelectorAll('.selection-bar button:not([hidden])')].every(b => {
    const r = b.getBoundingClientRect();
    return r.x >= 0 && r.right <= innerWidth && r.bottom <= innerHeight;
  })`), true);
  await page('Emulation.setDeviceMetricsOverride', {width:1440,height:960,deviceScaleFactor:1,mobile:false});
  await click('.start-review');
  await wait("document.querySelector('.review-work .canvas') && !document.querySelector('[data-review=accept]').hidden");
  const beforeReview = await ev("st.counts()");
  await click('[data-review=accept]');
  await wait("document.querySelector('dialog[open] [value=accept]')");
  await ev("window.cancelled = new Promise(resolve => document.querySelector('dialog').addEventListener('close', () => resolve(true), { once: true })); true");
  await click('dialog [value=cancel]');
  await ev('window.cancelled');
  assert.deepEqual(await ev("st.counts()"), beforeReview);
  await key('KeyA','a');
  await wait("document.querySelector('dialog[open] [value=accept]')");
  await click('dialog [value=accept]');
  await wait("!st.history.pending && st.counts().picks > 1 && st.counts().rejects > 0");
  await click('[data-review=undo]');
  await wait("!st.history.pending && st.counts().picks === 1 && st.counts().rejects === 0");
  await click('[data-review=summary]');
  await wait("document.querySelector('dialog[open] .summary-stats')");
  assert.equal(await ev("document.querySelectorAll('.summary-picks img').length"), 1);
  await click('dialog [value=cancel]');
  await key('KeyG','g');
  await wait("document.querySelector('.selection-bar')");
  await key('KeyZ', 'z'); // без Ctrl это масштаб; никаких решений не меняет
  assert.equal(await ev("st.counts().picks"), 1);
  // Окно экспорта выборки (её собирают в Атласе): число кадров, миниатюра, план сервера.
  await ev(`(async () => {
    const { exportSet } = await import('/static/ui/exportset.js');
    exportSet.clear(); exportSet.add([{ shoot: st.id, id: st.byPath.get(paths[1]).id }]);
    await (await import('/static/ui/exporting.js')).exportSelectionDialog();
  })()`);
  assert.equal(await ev("document.querySelector('.export-summary strong').textContent"), '1');
  assert.ok(await ev(`document.querySelector('.export-thumbs img').src.includes(encodeURIComponent(st.byPath.get(paths[1]).id))`));
  await wait("document.querySelector('dialog[open] [data-names] li')");
  assert.equal(await ev("document.querySelector('dialog[open] [data-names] li').textContent"), await ev('paths[1]'));
  await screenshot('export-1440');
  await click('dialog [value=cancel]');
  await ev(`import('/static/ui/exportset.js').then(({ exportSet }) => exportSet.clear())`);
  // Повторная отправка формы не создаёт второе задание, кнопки показывают занятость.
  assert.deepEqual(await ev(`(async()=>{
    const {openDialog}=await import('/static/ui/shell.js'); let calls=0, release;
    const form=openDialog('<h2>Проверка ожидания</h2><button value="save">Продолжить</button>',()=>{calls++;return new Promise(r=>release=r)});
    form.requestSubmit(); form.requestSubmit(); const busy=form.getAttribute('aria-busy');
    release(true); await Promise.resolve(); return [calls,busy];
  })()`), [1,'true']);
  await route(`#/s/${shoot}/p/red_0.jpg`, "document.querySelector('.loupe .panel .measurements')");
  await key('KeyD','d');
  assert.equal(await ev("document.querySelector('.filmstrip').hidden"), true);
  await key('KeyD','d');
  assert.equal(await ev("document.querySelector('.filmstrip').hidden"), false);
  await key('KeyL','l');
  await wait("document.body.classList.contains('lights-out')");
  await key('Escape','Escape');
  await wait("!document.body.classList.contains('immersive')");
  await ev("document.querySelector('.panel-resizer').focus()");
  const oldWidth = await ev("document.querySelector('.panel').offsetWidth");
  await key('ArrowLeft', 'ArrowLeft');
  assert.equal(await ev("document.querySelector('.panel').offsetWidth"), oldWidth + 20);
  await click('.measurements > summary');
  await wait("prefs.get('fold.measurements') === true");
  await ev("document.activeElement.blur()"); await key('ArrowRight','ArrowRight');
  await wait("document.querySelector('.panel h2').textContent === 'red_1.jpg'");
  await wait("document.querySelector('.measurements')");
  assert.equal(await ev("document.querySelector('.measurements').open"), true);
  await route('#/', "document.querySelector('.library-resume a')");
  assert.match(await ev("document.querySelector('.library-resume a').hash"), /red_1.jpg/);
  await click('.library-resume a'); await wait("document.querySelector('.panel h2')?.textContent === 'red_1.jpg'");
  // Закрепление сохраняет опорный кадр; меняется соседний кандидат и его ссылка.
  await route(`#/s/${shoot}/c/red_0.jpg/red_1.jpg`, "document.querySelectorAll('.pane').length === 2");
  await click('.pane [data-action=pin]');
  await click('.candidate-controls [data-step="1"]');
  await wait("document.querySelectorAll('.pane .name')[1].textContent === 'red_2.jpg'");
  assert.equal(await ev("document.querySelector('.pane .name').textContent"), 'red_0.jpg');
  assert.equal(await ev("document.querySelectorAll('.pane.pinned').length"), 1);
  assert.match(await ev('location.hash'), /red_0.jpg\/red_2.jpg$/);
  await screenshot('compare-1440');
  // Настройки движения и плотности применяются и после перезагрузки.
  await click('#appearance-button');
  await ev(`document.querySelector('[name=motion]').value='reduce';document.querySelector('[name=density]').value='compact'`);
  await click('dialog [value=save]');
  assert.equal(await ev('document.body.dataset.motion'), 'reduce');
  await page('Page.reload'); await wait("document.querySelector('.pane')");
  assert.equal(await ev('document.body.dataset.density'), 'compact');
  await route('#/atlas?scope=library&mode=graph', "window.__atlas?.renderer()?.layout");
  await wait("window.__atlas?.renderer()?.reduceMotion === true");
  const zoom = await ev('__atlas.renderer().view.scale');
  await click('[data-map=in]');
  await wait(`__atlas.renderer().view.scale > ${zoom} * 1.2`);
  await click('[data-map=fit]');
  await wait("!__atlas.renderer().goal");
  await click('.atlas-settings > summary');
  await ev(`document.querySelector('[data-links]').value='none'; document.querySelector('[data-links]').dispatchEvent(new Event('change'))`);
  assert.equal(await ev('__atlas.renderer().linkMode'), 'none');
  await ev(`document.querySelector('[data-links]').value='context'; document.querySelector('[data-links]').dispatchEvent(new Event('change'))`);
  assert.equal(await ev('__atlas.renderer().linkMode'), 'context');
  // На пути к диску и обратно обложка растворяется до того, как круг вырастет за её края.
  await click('[data-layout=similarity]');
  await wait("__atlas.layout()?.mode === 'similarity' && __atlas.renderer().morph.value === 1 && !__atlas.renderer().goal");
  const discAt = async diameter => ev(`(async () => {
    const r = __atlas.renderer();
    const hub = r.layout.hubs.reduce((a, b) => a.r > b.r ? a : b);
    r.setCameraState([hub.x, hub.y, ${diameter} / (2 * hub.r + 0.7), 0, 0, 0]);
    await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(() => requestAnimationFrame(resolve))));
    const label = document.querySelector('.atlas-label[data-hub="' + r.layout.hubs.indexOf(hub) + '"]:not([hidden])');
    const box = r.canvas.getBoundingClientRect();
    const x = box.left + box.width / 2, y = box.top + box.height / 2;
    return { cover: label.classList.contains('cluster-overview'), opacity: Number(getComputedStyle(label).opacity),
      above: label.getBoundingClientRect().bottom < y, blocksCentre: label.contains(document.elementFromPoint(x, y)) };
  })()`);
  const widths = [60, 68, 76, 84, 92, 112];
  const zoomIn = [];
  for (const width of widths) zoomIn.push(await discAt(width));
  assert.ok(zoomIn[0].cover);
  assert.ok(zoomIn.every(s => s.opacity === 1), 'подписи видны при остановке в любом масштабе');
  assert.ok(zoomIn.slice(-2).every(s => !s.cover && s.above && !s.blocksCentre));
  // Порог при возврате отличается: микродвижение не переключает вид туда-обратно.
  assert.equal((await discAt(81)).cover, false);
  assert.equal((await discAt(60)).cover, true);
  assert.equal((await discAt(81)).cover, true);
  assert.equal((await discAt(86)).cover, false);
  // События есть и до завершения фоновой смысловой группировки.
  await click('[data-layout=time]');
  await wait("__atlas.layout()?.mode === 'time' && document.querySelector('.atlas-label[data-group]:not([data-group=\"-1\"]):not([hidden])')");
  await ev("document.querySelector('.atlas-label[data-group]:not([data-group=\"-1\"]):not([hidden])').focus(); window.labelBefore=document.activeElement.outerHTML");
  await key('Enter','Enter');
  await wait("__atlas.model.focusGroup");
  assert.equal(await ev("document.querySelector('.atlas').classList.contains('has-selection')"),true);
  await click('[data-map=up]'); await wait("!__atlas.model.focusGroup");
  // Ручной масштаб прерывает полёт: камера не перетягивает управление обратно.
  assert.equal(await ev(`(async()=>{const r=__atlas.renderer();r.reduceMotion=false;const before={...r.view};
    const flight=r.flyTo([before.x+100,before.y+100,0],1,250);r.zoomAt(r.width/2,r.height/2,1.3);await flight;
    r.reduceMotion=true;return Math.abs(r.view.x-before.x)<.01 && Math.abs(r.view.y-before.y)<.01;})()`),true);
  await click('[data-map=fit]');
  await screenshot('atlas-1440');
  const formats=[];
  for (const width of [390,768,1280,1440,1920]) {
    await page('Emulation.setDeviceMetricsOverride',{width,height:900,deviceScaleFactor:1,mobile:false});
    for (const [name,hash,ready] of [
      ['library','#/',"document.querySelector('.shoot-card')"],
      ['grid',`#/s/${shoot}`,"document.querySelector('.cell')"],
      ['photo',`#/s/${shoot}/p/red_0.jpg`,"document.querySelector('.loupe .stage .canvas')"],
      ['atlas','#/atlas?scope=library&mode=graph',"window.__atlas?.renderer()?.layout && document.querySelector('.atlas')"],
    ]) {
      await route(hash,ready);
      await ev('new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))');
      const geometry=await ev(`({page:document.documentElement.scrollWidth, width:innerWidth, view:document.querySelector('#view').getBoundingClientRect().toJSON(), panel:document.querySelector('.loupe .panel')?.hidden})`);
      assert.ok(geometry.page <= width,`${name} overflows at ${width}: ${geometry.page}`);
      assert.ok(geometry.view.width > 200 && geometry.view.height > 200,`${name} collapsed at ${width}`);
      if(name==='photo' && width<=900) assert.equal(geometry.panel,true);
      if(name==='atlas') {
        await click('[data-map=fit]');
        const frame=await ev(`(() => {const r=__atlas.renderer(); const p=r.projectAll();return [...__atlas.model.visible].every((v,i)=>!v||!Number.isFinite(p[i*3])||(p[i*3]>=0&&p[i*3]<=r.width&&p[i*3+1]>=0&&p[i*3+1]<=r.height));})()`);
        assert.equal(frame,true,`atlas fit ${width}`);
      }
      await screenshot(`${name}-${width}`); formats.push([name,width]);
    }
  }
  assert.deepEqual(errors, []);
  console.log(JSON.stringify({ok:true,formats,errors,output}));
} catch (error) {
  await fs.writeFile(`${output}/failure.json`, JSON.stringify({error:String(error),networkErrors,errors,page:await ev("({hash:location.hash,view:document.querySelector('#view')?.innerText?.slice(0,1200)})")},null,2));
  throw error;
} finally {await send('Target.closeTarget',{targetId});ws.close();}
