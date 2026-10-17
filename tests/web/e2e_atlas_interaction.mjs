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
  if (m.method === 'Network.requestWillBeSent') requests.set(m.params.requestId,new URL(m.params.request.url).pathname);
  if (m.method === 'Network.loadingFailed') networkErrors.push({path:requests.get(m.params.requestId),...m.params});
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
  throw new Error(`timeout: ${q}\n${JSON.stringify(await ev(`({hash:location.hash,active:document.activeElement?.outerHTML?.slice(0,600),groups:window.__atlas?.layout()?.hubs.map(h=>({kind:h.kind,group:h.group,name:h.name}))})`))}`);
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
const pause = ms => new Promise(r => setTimeout(r, ms));
const change = async (selector, value) => ev(`(() => {const e=document.querySelector(${JSON.stringify(selector)});e.value=${JSON.stringify(value)};e.dispatchEvent(new Event('change'));})()`);
const pointer = (type, p, count = 1, buttons = 0) => page('Input.dispatchMouseEvent', {type,...p,button:type==='mouseMoved'&&!buttons?'none':'left',buttons,clickCount:count});
const fitsMinimap = `(() => {
  const a=__atlas,r=a.renderer(),m=a.minimap,p=r.kind==='graph'?r.to:r.kind==='2d'?r.flat:r.positions;
  const stride=r.kind==='3d'?3:2,axis=r.kind==='3d'?2:1;
  let x0=Infinity,x1=-Infinity,y0=Infinity,y1=-Infinity;
  for(let i=0;i<a.model.n;i++)if(a.model.visible[i]&&Number.isFinite(p[i*stride])){
    x0=Math.min(x0,p[i*stride]);x1=Math.max(x1,p[i*stride]);y0=Math.min(y0,p[i*stride+axis]);y1=Math.max(y1,p[i*stride+axis]);
  }
  return Math.abs(m.cx-(x0+x1)/2)<.001&&Math.abs(m.cy-(y0+y1)/2)<.001&&Math.abs(m.scale-(m.size-12)/Math.max(x1-x0,y1-y0,1e-6))<.001;
})()`;
const report = {};
try {
  await fs.mkdir(output,{recursive:true});
  const {windowId}=await send('Browser.getWindowForTarget',{targetId});
  await send('Browser.setWindowBounds',{windowId,bounds:{width:1440,height:1040}});
  await page('Runtime.enable'); await page('Page.enable'); await page('Network.enable');
  await page('Emulation.setDeviceMetricsOverride',{width:1440,height:960,deviceScaleFactor:1,mobile:false});
  await page('Page.navigate',{url:`${url}#/atlas?scope=library&mode=graph&layout=time`}); await page('Page.bringToFront');
  await wait("window.__atlas?.layout()?.mode==='time' && __atlas.layout().hubs.length===3");
  await wait("__atlas.renderer().morph.value===1 && !__atlas.renderer().goal");
  await click('.atlas-settings > summary');
  await ev("__atlas.renderer().setCameraState([0,0,5,0,0,0])");
  await wait("__atlas.renderer().dots.every(d=>d.visible) && __atlas.renderer().cards.every(c=>!c.visible)");
  assert.equal(await ev("__atlas.renderer().dots.reduce((n,d)=>n+d.geometry.attributes.position.count,0)"),27);
  await ev("__atlas.renderer().setCameraState([0,0,15,0,0,0])");
  await wait("__atlas.renderer().dots.every(d=>!d.visible) && __atlas.renderer().cards.every(c=>c.visible)");
  await wait("document.querySelector('.cluster-overview:not([hidden])')");
  await click('[data-covers]');
  await wait("!document.querySelector('.cluster-overview:not([hidden])')");
  assert.equal(await ev("JSON.parse(localStorage.getItem('photoranker.atlas.v2')).covers"),false);
  // Анимация не оставляет на миникарте прежнюю раскладку ни в одном из трёх режимов.
  report.minimap={};
  for(const mode of ['graph','3d','2d']) {
    await route(`#/atlas?scope=library&mode=${mode}&layout=similarity`, `window.__atlas?.mode()==='${mode}'`);
    await pause(800);
    await click('[data-layout=time]');
    await wait("__atlas.model.layout==='time'"); await pause(850);
    assert.equal(await ev(fitsMinimap),true,`minimap ${mode}`); report.minimap[mode]=true;
  }
  await route('#/atlas?scope=library&mode=graph&layout=time',"window.__atlas?.mode()==='graph' && __atlas.layout()?.mode==='time'");
  await pause(700);
  await ev("__atlas.renderer().frameAll(0)");
  await wait("document.querySelector('.atlas-label.draggable:not([hidden])')");
  assert.equal(await ev("document.querySelector('[data-covers]').checked"),false);
  // Подсветка меняет порядок подписей, но сохраняет кнопку и её кластер под фокусом.
  assert.equal(await ev(`(async()=>{const labels=[...document.querySelectorAll('.atlas-label.draggable:not([hidden])')];
    const el=labels.at(-1),hub=el.dataset.hub;el.focus();
    await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
    const stable=document.activeElement===el&&el.dataset.hub===hub;el.blur();return stable;})()`),true);
  const drag = await ev(`(() => {
    const el=[...document.querySelectorAll('.atlas-label.draggable:not([hidden])')].find(e=>{const b=e.getBoundingClientRect();return b.x>350&&b.right<1250&&b.y>200&&b.bottom<760}) ?? document.querySelector('.atlas-label.draggable:not([hidden])');
    const k=+el.dataset.hub,b=el.getBoundingClientRect(),r=__atlas.renderer(),h=r.layout.hubs[k];
    window.dragBefore={key:h.key,x:h.x,y:h.y,member:h.members[0],px:r.to[h.members[0]*2],py:r.to[h.members[0]*2+1],cam:r.cameraState(),scale:r.view.scale,geometry:r.cards[0].geometry.uuid};
    return {x:b.x+b.width/2,y:b.y+b.height/2,k};
  })()`);
  await pointer('mousePressed',{x:drag.x,y:drag.y},1,1);
  for(let i=1;i<=5;i++){await pointer('mouseMoved',{x:drag.x+12*i,y:drag.y+8*i},1,1);await pause(20);}
  await pointer('mouseReleased',{x:drag.x+60,y:drag.y+40});
  await pause(200);
  const moved=await ev(`(() => {const r=__atlas.renderer(),b=dragBefore,h=r.layout.hubs.find(h=>h.key===b.key);return {key:h.key,x:h.x,y:h.y,dx:h.x-b.x,dy:h.y-b.y,px:r.to[b.member*2]-b.px,py:r.to[b.member*2+1]-b.py,cam:r.cameraState(),scale:b.scale,geometry:r.cards[0].geometry.uuid===b.geometry,focus:!!__atlas.model.focusGroup};})()`);
  assert.ok(Math.abs(moved.dx-60/moved.scale)<.02,JSON.stringify(moved));
  assert.ok(Math.abs(moved.dy-40/moved.scale)<.02);
  assert.ok(Math.abs(moved.dx-moved.px)<.001 && Math.abs(moved.dy-moved.py)<.001);
  assert.deepEqual(moved.cam,await ev('dragBefore.cam')); assert.equal(moved.geometry,true); assert.equal(moved.focus,false);
  assert.equal(await ev(fitsMinimap),true);
  const saved=await ev("JSON.parse(localStorage.getItem('photoranker.atlas.v2')).positions");
  assert.ok(Object.keys(saved).length);
  report.drag=moved;
  await page('Page.reload'); await wait("window.__atlas?.layout()?.mode==='time'"); await pause(700);
  const restored=await ev(`(() => {const h=__atlas.layout().hubs.find(h=>h.key===${JSON.stringify(moved.key)});return [h.x,h.y]})()`);
  assert.ok(Math.abs(restored[0]-moved.x)<.001 && Math.abs(restored[1]-moved.y)<.001);
  assert.deepEqual(await ev("JSON.parse(localStorage.getItem('photoranker.atlas.v2')).positions"),saved);
  await click('.atlas-settings > summary');
  await click('[data-reset-positions]'); await pause(800);
  assert.deepEqual(await ev("JSON.parse(localStorage.getItem('photoranker.atlas.v2')).positions"),{});
  // На общем плане и при выключенном наведении нет ни попапа, ни полного projectAll.
  const point = async (scale) => ev(`(() => {const a=__atlas,r=a.renderer(),i=r.layout.hubs[0].members[0];r.setCameraState([r.to[i*2],r.to[i*2+1],${scale},0,0,0]);const b=r.canvas.getBoundingClientRect();return {x:b.x+b.width/2,y:b.y+b.height/2};})()`);
  await ev("window.projectCalls=0;const r=__atlas.renderer(),project=r.projectAll.bind(r);r.projectAll=(...args)=>{projectCalls++;return project(...args)}");
  await ev("window.pointerTrace=[];document.addEventListener('pointermove',e=>pointerTrace.push([e.target.className,e.buttons,e.clientX,e.clientY]),true)");
  const far=await point(15); await pointer('mouseMoved',far); await pause(400);
  assert.equal(await ev("document.querySelector('.atlas-hover').hidden"),true);
  const near=await point(80); await pointer('mouseMoved',{x:near.x+1,y:near.y+1}); await pause(400);
  report.hover=await ev(`({trace:pointerTrace,mode:document.querySelector('[data-hover]').value,dragging:__atlas.renderer().draggingHub,pick:__atlas.renderer().pick(__atlas.renderer().width/2+1,__atlas.renderer().height/2+1),html:document.querySelector('.atlas-hover').outerHTML,cam:__atlas.renderer().cameraState()})`);
  assert.equal(await ev("document.querySelector('.atlas-hover').hidden"),false);
  assert.equal(await ev('projectCalls'),0);
  await change('[data-hover]','off'); await pointer('mouseMoved',{x:near.x+2,y:near.y+2});await pause(400);
  assert.equal(await ev("document.querySelector('.atlas-hover').hidden"),true);
  await wait("!__atlas.renderer().raf");
  const frames=await ev('__atlas.renderer().renderer.info.render.frame'); await pause(150);
  assert.equal(await ev('__atlas.renderer().renderer.info.render.frame'),frames);
  report.idleFrames=0;
  // Мышь на дальнем плане при явно выбранном «Всегда» по-прежнему показывает превью.
  await change('[data-hover]','always'); const always=await point(15);await pointer('mouseMoved',{x:always.x+1,y:always.y+1});await pause(400);
  assert.equal(await ev("document.querySelector('.atlas-hover').hidden"),false);
  await change('[data-hover]','zoom');
  await screenshot('settings-and-map');
  // Первый щелчок меняет ширину карты. Второй открывает именно первоначальный кадр;
  // изображение уже видно, хотя сводку съёмки намеренно удерживаем на сети.
  await ev(`(async()=>{const {api}=await import('/static/ui/api.js');const photos=api.photos;window.summaryRequests=0;
    api.photos=async(...args)=>{summaryRequests++;await new Promise(r=>window.releaseSummary=r);return photos(...args)};})()`);
  const target=await point(100);
  const id=await ev('__atlas.model.ids[__atlas.layout().hubs[0].members[0]]');
  await pointer('mousePressed',target,1,1);await pointer('mouseReleased',target,1);
  await pause(80);
  await pointer('mousePressed',target,2,1);await pointer('mouseReleased',target,2);
  await wait("document.querySelector('.photo-opening .instant-photo') || document.querySelector('.photo-opening img')?.naturalWidth > 0");
  assert.match(await ev('location.hash'),new RegExp(id));
  assert.equal(await ev('summaryRequests'),1);
  await screenshot('opening-before-summary');
  report.open=await ev("performance.getEntriesByType('mark').filter(m=>m.name.startsWith('photo:')).map(m=>[m.name,m.startTime])");
  await ev('releaseSummary()');await wait("document.querySelector('.loupe .panel h2')");
  assert.equal(await ev('summaryRequests'),1);
  assert.equal(await ev("document.querySelector('.photo-opening')"),null);
  report.errors=errors;assert.deepEqual(errors,[]);
  console.log(JSON.stringify(report));
  await fs.writeFile(`${output}/report.json`,JSON.stringify(report,null,2));
} catch(error) {
  report.failure=String(error.stack ?? error);report.errors=errors;report.networkErrors=networkErrors;
  await fs.writeFile(`${output}/report.json`,JSON.stringify(report,null,2));
  await screenshot('failure').catch(()=>{});throw error;
} finally {await send('Target.closeTarget',{targetId});ws.close();}
