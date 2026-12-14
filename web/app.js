'use strict';

const byId = (id) => document.getElementById(id);
const statusNames = {open:'待拍摄',need_reference:'待补参照',need_side:'待补侧视',locked:'预测已锁定',stopped:'已结束',verified:'已复称'};
const editable = new Set(['open','need_reference','need_side']);
const page = { tab:'real', task:null, filter:'all', history:[], image:null, jpeg:null, points:[], zoom:1, busy:false, pending:null };
let config = {};
let imageRevision = 0;
const uid = () => globalThis.crypto?.randomUUID?.() || Date.now().toString(36) + '-' + Math.random().toString(36).slice(2);
const realName = (mode) => mode === 'practice' ? '合成练习' : '现场测量';
const statName = (value) => statusNames[value] || value || '待确认';
const policyName = (policy) => policy === 'candidate' ? '候选策略' : '规则策略';
const view = () => page.task?.status === 'need_side' ? 'side' : 'top';
const pretty = (n) => n == null || !Number.isFinite(Number(n)) ? '—' : Number(n).toLocaleString('zh-CN',{maximumFractionDigits:1});
function showNotice(message='',error=false) {
  const box=byId('notice');
  box.textContent=message; box.hidden=!message; box.classList.toggle('error',error);
}
async function api(path, body) {
  const controller = new AbortController();
  const timer = setTimeout(()=>controller.abort(),25000);
  try {
    const response = await fetch(path,{method:body === undefined ? 'GET' : 'POST',cache:'no-store',
      headers:body === undefined ? {} : {'Content-Type':'application/json'},body:body === undefined ? undefined : JSON.stringify(body),signal:controller.signal});
    let data;
    try { data=await response.json(); } catch { throw new Error('服务响应格式异常，请检查连接。'); }
    if (!response.ok) {
      const error=new Error(data.error || data.message || '请求未成功。');
      error.httpStatus=response.status; throw error;
    }
    return data;
  } catch(error) {
    if (error.name==='AbortError' || error instanceof TypeError) throw new Error('连接中断或响应超时。');
    throw error;
  } finally { clearTimeout(timer); }
}
async function action(fn) {
  if(page.busy) return;
  page.busy=true; document.querySelector('main').inert=true;
  try { await fn(); } catch(e) {
    const hint=page.pending ? ' 之前的提交状态待确认，请点“重试原提交”。' : '';
    showNotice((e.message || '操作未完成')+hint,true);
  } finally { page.busy=false; document.querySelector('main').inert=false; showRetry(); }
}
function showRetry(){
  let button=byId('retryMutation');
  if(!button) {
    button=document.createElement('button'); button.id='retryMutation'; button.className='secondary';
    button.textContent='重试原提交'; byId('notice').after(button);
    button.onclick=()=>action(async()=>{ const pending=page.pending; if (!pending) return; await commitPending(pending); });
  }
  button.hidden=!page.pending;
}
const taskUrl=(id)=>'/api/tasks/'+encodeURIComponent(id);
async function commitPending(pending) {
  try {
    const updated=await api(pending.path,pending.body);
    page.pending=null; setTask(updated); showNotice('记录已保存。'); return updated;
  } catch(e) {
    if(e.httpStatus>=400 && e.httpStatus<500) page.pending=null;
    throw e;
  }
}
async function mutate(suffix,body){
  if (page.pending) throw new Error('请先确认之前的提交。');
  const pending={path:taskUrl(page.task.id)+'/'+suffix,body:{...body,request_id:uid()}};
  page.pending=pending; return commitPending(pending);
}
function clearImage() {
  imageRevision+=1;
  page.image=null; page.jpeg=null; page.points=[]; page.zoom=1;
  byId('annotation').hidden=true; byId('refLength').value='';
  byId('markCanvas').style.width='100%'; byId('uploadInput').value=''; byId('cameraInput').value='';
}
function drawMarkings(){
  if (!page.image) return;
  const canvas=byId('markCanvas'),ctx=canvas.getContext('2d');
  canvas.width=page.image.width; canvas.height=page.image.height; ctx.drawImage(page.image,0,0);
  const ratio=canvas.width/Math.max(1,canvas.getBoundingClientRect().width);
  const colors=['#f4e841','#53dfed','#ff8ca1'];
  page.points.forEach((p,i)=>{
    const prev=page.points[i-1], color=colors[Math.floor(i/2)];
    if(i%2) {
      ctx.beginPath(); ctx.moveTo(prev.x,prev.y); ctx.lineTo(p.x,p.y);
      ctx.lineWidth=4.5*ratio; ctx.strokeStyle='#1a292b'; ctx.stroke(); ctx.lineWidth=2.4*ratio; ctx.strokeStyle=color; ctx.stroke();
    }
    ctx.beginPath(); ctx.arc(p.x,p.y,4*ratio,0,2*Math.PI); ctx.fillStyle=color; ctx.fill();
    ctx.lineWidth=1.4*ratio; ctx.strokeStyle='#162a23'; ctx.stroke();
    ctx.font='bold '+Math.round(13*ratio)+'px sans-serif'; ctx.lineWidth=3*ratio;
    ctx.strokeText(String(i+1),p.x+6*ratio,p.y-5*ratio); ctx.fillText(String(i+1),p.x+6*ratio,p.y-5*ratio);
  });
  const prompts=['点选参照线段的第一个端点','点选同一段已知长度的另一端','点选苹果横向宽度的一端','点选苹果横向宽度的另一端',
    view()==='side'?'点选苹果顶部':'点选俯视图中与宽度垂直的苹果边缘',
    view()==='side'?'点选苹果底部':'点选该方向相对的苹果边缘','六点已标完。确认参照长度后提交。'];
  byId('pointGuide').textContent=prompts[page.points.length]; byId('pointCount').textContent=page.points.length+' / 6';
  byId('undoBtn').disabled=!page.points.length; byId('resetBtn').disabled=!page.points.length;
  byId('zoomBtn').textContent=page.zoom===1?'放大 2 倍':'恢复原大';
  const lengths=['参照','宽',view()==='side'?'高':'第二轴'].flatMap((s,i)=>page.points.length>i*2+1 ? [s+' '+pretty(distance(i*2))+' px'] : []);
  byId('lengthInfo').textContent=lengths.join(' · ');
  byId('submitObservation').disabled=page.points.length!==6;
}
function distance(i) {
  const a=page.points[i], b=page.points[i+1];
  return Math.hypot(a.x-b.x,a.y-b.y);
}
function assignImage(canvas) {
  page.image=canvas; page.jpeg=canvas.toDataURL('image/jpeg',.85); page.points=[]; page.zoom=1;
  byId('refLength').value=''; byId('markCanvas').style.width='100%'; byId('annotation').hidden=false;
  drawMarkings();
}
async function readPhoto(file) {
  if (!file) return;
  if (!page.task || page.task.mode!=='real' || !editable.has(page.task.status)) return;
  if(file.size>40*1024*1024) throw new Error('请使用小于 40 MB 的照片。');
  const revision=++imageRevision, url=URL.createObjectURL(file);
  try {
    const img=new Image(); img.src=url;
    try { await img.decode(); } catch { throw new Error('此照片无法读取。请用 JPEG、PNG 或重新拍照。'); }
    if(revision!==imageRevision) return;
    const scale=Math.min(1,1280/Math.max(img.naturalWidth,img.naturalHeight));
    const canvas=document.createElement('canvas');
    canvas.width=Math.max(1,Math.round(img.naturalWidth*scale)); canvas.height=Math.max(1,Math.round(img.naturalHeight*scale));
    const ctx=canvas.getContext('2d'); ctx.fillStyle='white'; ctx.fillRect(0,0,canvas.width,canvas.height);
    ctx.drawImage(img,0,0,canvas.width,canvas.height); assignImage(canvas); showNotice();
  } finally { URL.revokeObjectURL(url); }
}
function makePractice(annotate=false) {
  if(page.task?.mode!=='practice') throw new Error('仅合成练习可生成图像。');
  const side=view()==='side', canvas=document.createElement('canvas'); canvas.width=600; canvas.height=390;
  const ctx=canvas.getContext('2d'); ctx.fillStyle='#e8e4ce'; ctx.fillRect(0,0,600,390);
  const cx=265,cy=210,rx=112,ry=side?97:89;
  const grad=ctx.createRadialGradient(cx-32,cy-42,4,cx,cy,140);
  grad.addColorStop(0,'#edac73'); grad.addColorStop(.5,'#bc5547'); grad.addColorStop(1,'#7b3434');
  ctx.fillStyle=grad; ctx.beginPath(); ctx.ellipse(cx,cy,rx,ry,0,0,Math.PI*2); ctx.fill();
  ctx.strokeStyle='#674f35'; ctx.lineWidth=7; ctx.beginPath(); ctx.moveTo(cx,side?cy-ry+1:cy);ctx.lineTo(cx+8,side?cy-ry-12:cy-16);ctx.stroke();
  ctx.fillStyle='#fffdf3'; ctx.fillRect(438,90,63,180);
  ctx.lineWidth=3;ctx.strokeStyle='#242b25';ctx.beginPath();ctx.moveTo(462,106);ctx.lineTo(462,256);ctx.stroke();
  ctx.fillStyle='#242b25';
  for(let i=0;i<=5;i++){const y=106+i*30;ctx.fillRect(455,y,14,2);}
  ctx.font='16px sans-serif';ctx.fillStyle='#334a3b';ctx.fillText('50 mm',439,292);
  ctx.fillStyle='#554520'; ctx.font='bold 18px sans-serif'; ctx.fillText('合成练习图 · '+(side?'侧视':'俯视'),20,34);
  assignImage(canvas); byId('refLength').value='50';
  if(annotate){page.points=[[462,106],[462,256],[cx-rx,cy],[cx+rx,cy],[cx,cy-ry],[cx,cy+ry]].map(([x,y])=>({x,y})); drawMarkings();}
}
async function observe(flags={}){
  if(!page.jpeg) throw new Error('请先拍照、选择照片或生成练习图，再提交本视角。');
  const payload={view:view(),supported:true,same_object:true,reference_ok:true,image_data:page.jpeg,...flags};
  if(payload.supported && payload.same_object && payload.reference_ok){
    const mm=Number(byId('refLength').value);
    if(page.points.length!==6 || !Number.isFinite(mm) || mm<=0 || [0,2,4].some(i=>distance(i)<1)) throw new Error('请填写有效的毫米数，并标出三对互不重合的端点。');
    payload.measurement={reference_mm:mm,reference_px:distance(0),width_px:distance(2),height_px:distance(4)};
  }
  return mutate('observe',payload);
}
function stats(values){
  const dl=byId('resultStats'); dl.replaceChildren();
  for (const [name,value] of values) {
    const box=document.createElement('div'),dt=document.createElement('dt'),dd=document.createElement('dd');
    dt.textContent=name; dd.textContent=pretty(value); box.append(dt,dd); dl.append(box);
  }
}
function showObservations(t){
  const rows=byId('observations'); rows.replaceChildren();
  if(!t.observations?.length){rows.textContent='尚无采集记录。';return;}
  t.observations.forEach((o,i)=>{
    const line=document.createElement('div'); line.className='observation';
    const label=document.createElement('span');
    const flags=[o.supported===false?'不支持':null,o.same_object===false?'对象更换':null,o.reference_ok===false?'参照无效':null].filter(Boolean);
    label.textContent='第 '+(i+1)+' 张 · '+(o.view==='side'?'侧视':'俯视')+(flags.length?' · '+flags.join('、'):'');
    line.append(label);
    if (o.measurement?.reference_mm!=null){
      const dims=document.createElement('span');
      const axes=Array.isArray(o.dimensions_cm)?' · 两轴 '+o.dimensions_cm.map(pretty).join(' × ')+' cm':'';
      dims.textContent='参照 '+pretty(o.measurement.reference_mm)+' mm'+axes;line.append(dims);
    }
    if(o.decision){
      const d=o.decision, reason=document.createElement('span');
      const unit=t.policy==='candidate'?' 克':'';
      const precision=t.policy==='candidate'?2:3;
      reason.textContent=(t.policy==='candidate'?'预计绝对误差改善 ':'轮廓轴比偏离量 ')+d.score.toFixed(precision)+unit+'，触发阈值 '+d.threshold.toFixed(precision)+unit+'。'+(d.request_side?'请求侧视。':'首图直接估算。');
      line.append(reason);
    }
    if(o.image_url){
      try { const url=new URL(o.image_url,location.href); if(url.origin===location.origin){const a=document.createElement('a'); a.href=url.href; a.target='_blank'; a.rel='noopener'; a.textContent='查看照片'; line.append(a);} }catch {}
    }
    rows.append(line);
  });
  if(t.locked_at){
    const timing=document.createElement('p');
    timing.textContent='预测锁定 '+new Date(t.locked_at).toLocaleString('zh-CN')+(t.verified_at?' · 复称记录 '+new Date(t.verified_at).toLocaleString('zh-CN'):'');
    rows.append(timing);
  }
}
function setTask(t) {
  if(!t?.id || !statusNames[t.status]) throw new Error('任务信息不完整，请刷新后再试。');
  clearImage(); page.task=t; renderTask();
}
function renderTask(){
  const t=page.task, practice=t.mode==='practice', active=editable.has(t.status), side=view()==='side';
  byId('setupPanel').hidden=true; byId('historyPanel').hidden=true; byId('taskPanel').hidden=false;
  byId('taskKind').textContent=practice?'合成练习 · 独立记录':'现场记录';
  byId('taskKind').classList.toggle('practice',practice); byId('taskState').textContent=statName(t.status);
  byId('taskTitle').textContent=t.object_id || t.id;
  byId('taskMeta').textContent=[policyName(t.policy),t.model_version,t.calibrated?'已校准':'未校准原型','记录 '+t.id].filter(Boolean).join(' · ');
  byId('taskMessage').textContent=t.message || statName(t.status);
  byId('observePanel').hidden=!active; byId('photoInputs').hidden=practice; byId('generateBtn').hidden=!practice;
  byId('viewHeading').textContent=side?'补拍侧视图':t.status==='need_reference'?'补拍带参照的俯视图':'采集俯视图';
  byId('viewHelp').textContent=(side?'侧面拍摄同一颗苹果，重新点标本张照片的参照、宽和高。':'正上方拍摄整颗苹果与参照物，标出苹果宽度和与其垂直的第二轴。')+' 将参照线段放在与测量截面相近的平面。'+(t.status==='open'?'':' 这是唯一一次补拍。');
  const locked=t.status==='locked', verified=t.status==='verified';
  byId('resultPanel').hidden=!(locked || verified);
  if(locked || verified){
    const values=[['已锁定估重（克）',t.prediction_g]];
    if(verified) values.push([practice?'练习真值（克）':'复称真值（克）',t.truth_g],['绝对误差（克）',t.error_g]);
    stats(values);
  }
  byId('verifyForm').hidden=!locked; byId('truthWeight').value='';
  document.querySelector('label[for=truthWeight]').textContent=practice?'合成练习参考重量（克）':'电子秤实测重量（克）';
  byId('verifyForm').querySelector('button').textContent=practice?'保存练习参考重量':'保存复称真值';
  byId('backBtn').textContent=page.tab==='history'?'返回历史记录':'返回新建测量';
  showObservations(t);
}
async function openTab(name) {
  if(page.pending) throw new Error('之前的提交仍待确认。');
  page.tab=name; page.task=null; clearImage(); showNotice();
  document.querySelectorAll('[data-tab]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.tab===name)));
  byId('taskPanel').hidden=true; byId('setupPanel').hidden=name==='history'; byId('historyPanel').hidden=name!=='history';
  if(name==='history'){await loadHistory(); return;}
  const practice=name==='practice';
  byId('setupKicker').textContent=practice?'合成样例':'现场记录'; byId('setupKicker').classList.toggle('practice',practice);
  byId('setupTitle').textContent=practice?'练习点标与复称':'新建苹果测量';
  byId('setupText').textContent=practice?'程序生成示意图，记录始终标记为合成练习。可手动点标或一键演示，不计作现场实测。':'每个编号对应一颗苹果。请准备一段已知长度的参照物和用于复称的电子秤。';
  byId('objectId').value=practice?'练习苹果':'';
  byId('startBtn').textContent=practice?'开始手动练习':'开始现场测量';
  byId('autoDemo').hidden=!practice;
}
async function startTask(){
  const id=byId('objectId').value.trim();
  if (!id || id.length>64) throw new Error('请填写 1 到 64 个字符的苹果编号。');
  if(page.tab==='history') throw new Error('请从现场测量或合成练习新建记录。');
  if(page.pending) throw new Error('请先确认之前的提交。');
  const pending={path:'/api/tasks',body:{object_id:id,policy:byId('policy').value,mode:page.tab,request_id:uid()}};
  page.pending=pending;
  const task=await commitPending(pending);showNotice();return task;
}
async function runDemo(){
  if(page.tab!=='practice') return;
  await startTask(); makePractice(true); await observe();
  if(page.task.status==='need_side' || page.task.status==='need_reference'){makePractice(true); await observe();}
  if(page.task.status==='locked') await mutate('verify',{weight_g:170});
  const views=(page.task.observations||[]).map(o=>o.view==='side'?'侧视':'俯视').join('、');
  showNotice('合成演示结束：'+views+'。图像、点标和 170 克参考值均为演示用模拟数据。');
}
function renderList(){
  const rows=byId('historyList'); rows.replaceChildren();
  const entries=page.history.filter(t=>page.filter==='all'||t.mode===page.filter);
  if(!entries.length){rows.textContent='暂无符合条件的记录。';return;}
  for (const t of entries){
    const b=document.createElement('button'); b.type='button';b.className='row-record';
    const title=document.createElement('strong');title.textContent=t.object_id || t.id;
    const sub=document.createElement('small');sub.textContent=[realName(t.mode),statName(t.status),policyName(t.policy),t.id].filter(Boolean).join(' · ');
    b.append(title,sub); b.onclick=()=>action(async()=>{setTask(await api(taskUrl(t.id)));showNotice();});rows.append(b);
  }
}
async function loadHistory(){
  const data=await api('/api/tasks'); page.history=Array.isArray(data)?data:data.tasks || [];
  page.history.sort((a,b)=>String(b.created_at || '').localeCompare(String(a.created_at || ''))); renderList();
}
function wire(){
  document.querySelectorAll('[data-tab]').forEach(b=>b.onclick=()=>action(()=>openTab(b.dataset.tab)));
  document.querySelectorAll('[data-filter]').forEach(b=>b.onclick=()=>{page.filter=b.dataset.filter;document.querySelectorAll('[data-filter]').forEach(f=>f.setAttribute('aria-pressed',String(f===b)));renderList();});
  byId('setupForm').onsubmit=e=>{e.preventDefault();action(startTask);};
  byId('autoDemo').onclick=()=>action(runDemo);
  byId('generateBtn').onclick=()=>action(()=>makePractice());
  for(const input of [byId('cameraInput'),byId('uploadInput')]) input.onchange=()=>action(async()=>{await readPhoto(input.files[0]);input.value='';});
  const canvas=byId('markCanvas');
  canvas.onclick=e=>{
    if(!page.image||page.points.length>=6) return;
    const r=canvas.getBoundingClientRect();
    page.points.push({x:(e.clientX-r.left)*canvas.width/r.width,y:(e.clientY-r.top)*canvas.height/r.height});drawMarkings();
  };
  byId('undoBtn').onclick=()=>{page.points.pop();drawMarkings();};
  byId('resetBtn').onclick=()=>{page.points=[];drawMarkings();};
  byId('zoomBtn').onclick=()=>{page.zoom=page.zoom===1?2:1; canvas.style.width=(100*page.zoom)+'%';drawMarkings();};
  byId('submitObservation').onclick=()=>action(()=>observe());
  byId('noReference').onclick=()=>action(()=>observe({reference_ok:false}));
  byId('unsupported').onclick=()=>action(()=>observe({supported:false}));
  byId('objectChanged').onclick=()=>action(()=>observe({same_object:false}));
  byId('stopTask').onclick=()=>{if(confirm('确认结束这次采集？结束后将保留本条记录。'))action(()=>mutate('stop',{}));};
  byId('verifyForm').onsubmit=e=>{
    e.preventDefault();action(async()=>{
      if(page.task?.status!=='locked') throw new Error('请先完成采集并锁定预测。');
      const weight=Number(byId('truthWeight').value);if(!Number.isFinite(weight)||weight<=0) throw new Error('请填写正数重量。');
      await mutate('verify',{weight_g:weight});
    });
  };
  byId('refreshTask').onclick=()=>action(async()=>{
    const before=page.task, saved=await api(taskUrl(before.id));
    if(page.pending && saved.status===before.status && saved.observations?.length===before.observations?.length) {
      showNotice('服务器暂未显示本次提交，请重试原提交。',true); return;
    }
    page.pending=null;setTask(saved);showNotice('已读取服务器上的记录。');
  });
  byId('backBtn').onclick=()=>action(()=>openTab(page.tab));
  byId('reloadHistory').onclick=()=>action(async()=>{await loadHistory();showNotice('历史记录已刷新。');});
}
async function boot(){
  wire();showRetry();
  try { config=await api('/api/config');byId('serviceState').textContent='服务已连接';
    byId('modelLine').textContent='模型 '+(config.model_version||config.version||'未标注')+' · '+(config.calibrated?'已加载实测校准模型':'尚未校准，输出仅供原型验证');
  }catch(e){byId('serviceState').textContent='服务未连接';byId('modelLine').textContent='请确认本机服务已启动后刷新页面。';showNotice(e.message,true);}
}
boot();
