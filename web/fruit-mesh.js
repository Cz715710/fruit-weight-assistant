/* Local Canvas viewers. Geometry is expressed in millimetres unless the point cloud declares otherwise. */
(() => {
  'use strict';
  const TAU = Math.PI * 2;
  const profiles = 64;
  const sectors = 28;
  const finite = Number.isFinite;
  const positive = n => finite(n) && n > 0;
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const viewers = new WeakMap();
  const hosts = new WeakMap();
  const names = {revolved: '轮廓旋转近似', ellipsoid: '三轴椭球近似'};

  function moments(points) {
    // Integrate over polygon area, not the distribution of the sampled boundary vertices.
    let area2 = 0, sx = 0, sy = 0, xx = 0, yy = 0, xy = 0;
    const [ox, oy] = points[0];
    for (let i = 0; i < points.length; i++) {
      const p = points[i], q = points[(i + 1) % points.length];
      const x = p[0] - ox, y = p[1] - oy, a = q[0] - ox, b = q[1] - oy;
      const c = x * b - a * y;
      area2 += c;
      sx += (x + a) * c; sy += (y + b) * c;
      xx += (x*x + x*a + a*a) * c; yy += (y*y + y*b + b*b) * c;
      xy += (2*x*y + x*b + a*y + 2*a*b) * c;
    }
    if (Math.abs(area2) < 1e-7) return null;
    const cx = sx / (3 * area2), cy = sy / (3 * area2);
    const vx = xx / (6 * area2) - cx*cx, vy = yy / (6 * area2) - cy*cy;
    const cov = xy / (12 * area2) - cx*cy;
    return {centroid: [cx + ox, cy + oy], orientation_rad: .5 * Math.atan2(2*cov, vx-vy)};
  }

  function contourRows(mask, metrics, mmPerPixel, depthRatio) {
    if (!Array.isArray(mask) || mask.length < 3 || !positive(mmPerPixel) ||
        !mask.every(p => Array.isArray(p) && p.length >= 2 && finite(p[0]) && finite(p[1]))) return null;
    const m = metrics && finite(metrics.orientation_rad) && metrics.centroid?.every(finite) ? metrics : moments(mask);
    if (!m) return null;
    const c = Math.cos(m.orientation_rad), s = Math.sin(m.orientation_rad);
    const points = mask.map(([x, y]) => {
      const dx = x - m.centroid[0], dy = y - m.centroid[1];
      return [(dx*c + dy*s)*mmPerPixel, (-dx*s + dy*c)*mmPerPixel];
    });
    const xs = points.map(p => p[0]), lo = Math.min(...xs), hi = Math.max(...xs);
    if (!(hi > lo)) return null;
    const rows = [];
    for (let step = 0; step <= profiles; step++) {
      const u = lo + (hi-lo)*step/profiles, intersections = [];
      for (let i = 0; i < points.length; i++) {
        const [a, v] = points[i], [b, w] = points[(i+1) % points.length];
        if (Math.abs(a-b) < 1e-12 || u < Math.min(a,b)-1e-9 || u > Math.max(a,b)+1e-9) continue;
        intersections.push(v + (w-v)*(u-a)/(b-a));
      }
      if (intersections.length < 2) continue;
      const ymin = Math.min(...intersections), ymax = Math.max(...intersections);
      const radius = (ymax-ymin)/2;
      rows.push([u, (ymax+ymin)/2, radius, radius*depthRatio]);
    }
    return rows.length >= 2 ? rows : null;
  }

  function ellipsoidRows(dim) {
    return Array.from({length: profiles + 1}, (_, i) => {
      const t = Math.PI*i/profiles, r = Math.sin(t)/2;
      return [-dim.major*Math.cos(t)/2, 0, dim.minor*r, dim.thickness*r];
    });
  }

  function bounds(points) {
    const lo = [Infinity,Infinity,Infinity], hi = [-Infinity,-Infinity,-Infinity];
    for (const p of points) for (let axis = 0; axis < 3; axis++) {
      lo[axis] = Math.min(lo[axis],p[axis]); hi[axis] = Math.max(hi[axis],p[axis]);
    }
    const center = hi.map((v,i) => v/2 + lo[i]/2);
    let radius = 0;
    for (const p of points) radius = Math.max(radius, Math.hypot(p[0]-center[0],p[1]-center[1],p[2]-center[2]));
    return {center, radius};
  }

  function surfaceFromRows(rows) {
    const vertices = [], faces = [];
    for (const [u,center,r,h] of rows) {
      for (let j = 0; j < sectors; j++) {
        const theta = TAU*j/sectors;
        vertices.push([u, h*Math.sin(theta), center+r*Math.cos(theta)]);
      }
    }
    function addFace(indices, ring, meridian) {
      let nx = 0, ny = 0, nz = 0;
      for (let i = 0; i < indices.length; i++) {
        const a = vertices[indices[i]], b = vertices[indices[(i+1)%indices.length]];
        nx += (a[1]-b[1])*(a[2]+b[2]);
        ny += (a[2]-b[2])*(a[0]+b[0]);
        nz += (a[0]-b[0])*(a[1]+b[1]);
      }
      const length = Math.hypot(nx,ny,nz);
      if (length > 1e-9) faces.push({indices, normal: [nx/length,ny/length,nz/length], ring, meridian});
    }
    for (let i = 0; i < rows.length-1; i++) for (let j = 0; j < sectors; j++) {
      const p = i*sectors, k = (j+1)%sectors;
      addFace([p+j,p+sectors+j,p+sectors+k,p+k], i%8===0, j%7===0);
    }
    const end = (rows.length-1)*sectors;
    addFace(Array.from({length:sectors},(_,j)=>j),false,false);
    addFace(Array.from({length:sectors},(_,j)=>end+sectors-1-j),false,false);
    return {vertices,faces,...bounds(vertices)};
  }

  function buildGeometry(instance, estimate, order, preferred) {
    const dim = instance?.dimensions_mm;
    if (!dim || ![dim.major,dim.minor,dim.thickness].every(positive)) return null;
    const evidence = order?.top_evidence || estimate?.top_evidence;
    const record = evidence?.instances?.find(i => i.instance_id === instance.instance_id);
    const scale = evidence?.reference?.scale_mm_per_px || instance.scale_mm_per_px;
    const desired = preferred || instance.selected_shape || estimate?.primary_shape || 'revolved';
    const ratio = clamp(dim.thickness/dim.minor,.4,1.6);
    const rows = ['revolved', 'geometry_mean'].includes(desired)
      ? contourRows(record?.mask || instance.mask, record?.metrics, scale, ratio) : null;
    const shape = rows ? 'revolved' : 'ellipsoid';
    const observed = estimate?.view_fusion?.provenance?.some(p => p.global_id === instance.instance_id && positive(p.observed_height_mm));
    const thickness = observed || estimate?.stage === 'side' ? '厚度来自侧视图' :
      positive(record?.height_mm) ? '厚度来自提交的高度' : '厚度由顶图两径推算';
    const source = shape === 'revolved' ? '按首图轮廓的横截面旋转生成' : '按本果长径、短径和厚度生成';
    const basis = desired === 'geometry_mean' ? '三维形状仅供参考。' :
      desired === 'revolved' && !rows ? '轮廓数据不足，当前显示椭球。' :
      (desired !== shape && !names[desired] ? '订单使用模板估重，当前显示尺寸椭球。' : '');
    return {...surfaceFromRows(rows || ellipsoidRows(dim)), shape, kind:'mesh', unit:'mm',
      title:names[shape], note:basis + source + '，' + thickness + '。未见部分按形状假设补齐。',
      rgb:instance.label === 'orange' || order?.species === 'orange' ? [192,121,59] : [108,147,103]};
  }

  // Size each point's paint footprint once, in the camera frame. Neighbours
  // must be close in the source photo, not just overlap after a rotation.
  function splatRadii(vertices, pixels, visible) {
    if (!Array.isArray(pixels) || pixels.length !== vertices.length || vertices.length > 1500 ||
        !finite(visible) || visible < vertices.length ||
        !pixels.every(p => Array.isArray(p) && p.length === 2 && p.every(finite))) return null;
    const step = Math.sqrt(visible / vertices.length);
    const order = pixels.map((_,i) => i).sort((a,b) => pixels[a][1]-pixels[b][1]);
    const local = vertices.map(() => []);
    for (let a = 0; a < order.length; a++) {
      const i = order[a], [x,y] = pixels[i], p = vertices[i];
      for (let b = a+1; b < order.length; b++) {
        const j = order[b], dy = pixels[j][1]-y, dx = pixels[j][0]-x;
        if (dy > 2*step) break;
        const d2 = dx*dx + dy*dy;
        if (!d2 || d2 > 4*step*step) continue;
        const q = vertices[j], span = Math.hypot(p[0]-q[0], p[1]-q[1]);
        if (!span || Math.abs(p[2]-q[2]) > 1.5*span) continue;
        const r = step * span / Math.sqrt(d2);
        local[i].push(r);
        local[j].push(r);
      }
    }
    // A single stray point or a sudden depth step cannot enlarge a sample.
    return local.map(row => row.length < 3 ? 0 : row.sort((a,b)=>a-b)[Math.floor(row.length/2)]);
  }

  function buildCloud(surface) {
    if (surface?.available === false || !Array.isArray(surface?.points)) return null;
    const vertices = [], colors = [];
    const unit = surface.unit || surface.units;
    const meters = unit === 'm';
    // Depth estimates arrive in OpenCV camera coordinates. Convert y/z into a right-handed viewer frame.
    const scale = meters ? 1000 : 1;
    for (let i = 0; i < surface.points.length; i++) {
      const p = surface.points[i];
      if (!Array.isArray(p) || p.length<3 || !p.slice(0,3).every(finite)) continue;
      const v = [p[0]*scale,-p[1]*scale,-p[2]*scale];
      if (!v.every(finite)) continue;
      vertices.push(v);
      const rgb = p.length>=6 ? p.slice(3,6) : surface.colors?.[i];
      colors.push(Array.isArray(rgb) && rgb.length===3 && rgb.every(finite) ?
        rgb.map(x=>clamp(Math.round(x),0,255)) : [57,121,120]);
    }
    if (!vertices.length) return null;
    const extent = bounds(vertices);
    if (!positive(extent.radius)) return null;
    const source = String(surface.method || surface.model || '');
    const radii = splatRadii(vertices, surface.pixel_xy, surface.visible_pixels);
    return {kind:'cloud', vertices, colors, radii, ...extent, unit:meters || unit==='mm' ? 'mm' : null,
      title:(/moge[\s_-]*2/i.test(source) ? 'MoGe-2 ' : '') + '单图可见点云', note:'显示 ' + vertices.length.toLocaleString('zh-CN') +
        ' 个预测表面点。未观测区域留空。' + (meters || unit==='mm' ? '' : '坐标使用相对尺度。')};
  }

  function rotateVector(p, cy,sy,cp,sp) {
    const z = -sy*p[0]+cy*p[2];
    return [cy*p[0]+sy*p[2], cp*p[1]-sp*z, sp*p[1]+cp*z];
  }
  function paint(canvas, data, yaw, pitch) {
    const width = Math.round(canvas.getBoundingClientRect().width);
    if (width < 1) return;
    const height = Math.round(canvas.getBoundingClientRect().height);
    if (height < 1) return;
    const dpr = clamp(window.devicePixelRatio || 1,1,2);
    if (canvas.width !== Math.round(width*dpr)) canvas.width = Math.round(width*dpr);
    if (canvas.height !== Math.round(height*dpr)) canvas.height = Math.round(height*dpr);
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(1,0,0,1,0,0);
    ctx.fillStyle = '#f0f4ee';
    ctx.fillRect(0,0,canvas.width,canvas.height);
    ctx.setTransform(dpr,0,0,dpr,0,0);
    const cy=Math.cos(yaw), sy=Math.sin(yaw), cp=Math.cos(pitch), sp=Math.sin(pitch);
    const scale = Math.min(width*.44,height*.43)/data.radius;
    const project = p => rotateVector(p,cy,sy,cp,sp);
    const screen = data.vertices.map(p => {
      const q = project(p.map((v,i)=>v-data.center[i]));
      return [width/2+scale*q[0], height*.48-scale*q[1], q[2]];
    });
    if (data.kind === 'cloud') {
      const sorted = screen.map((_,i)=>i).sort((a,b)=>screen[a][2]-screen[b][2]);
      const dot = clamp(Math.min(width,height)/Math.sqrt(screen.length)*.72,1,4);
      for (const i of sorted) {
        const p=screen[i]; ctx.fillStyle='rgb('+data.colors[i].join(',')+')';
        const radius = data.radii?.[i];
        if (positive(radius)) {
          // Paint one round footprint per sample. Do not generate vertices,
          // connect distant surfaces, or infer a hidden back side.
          ctx.beginPath();
          ctx.arc(p[0],p[1],clamp(radius*scale,1,7),0,TAU);
          ctx.fill();
        } else ctx.fillRect(p[0]-dot/2,p[1]-dot/2,dot,dot);
      }
    } else {
      const visible = [];
      for (const f of data.faces) {
        const n=project(f.normal);
        if (n[2] <= 0) continue;
        const z=f.indices.reduce((sum,i)=>sum+screen[i][2],0)/f.indices.length;
        visible.push({f,z,light:.62+.48*Math.max(0,-.43*n[0]+.68*n[1]+.58*n[2])});
      }
      visible.sort((a,b)=>a.z-b.z);
      ctx.lineJoin='round';
      for (const {f,light} of visible) {
        const poly=f.indices.map(i=>screen[i]);
        ctx.beginPath(); ctx.moveTo(poly[0][0],poly[0][1]);
        for (const p of poly.slice(1)) ctx.lineTo(p[0],p[1]);
        ctx.closePath();
        ctx.fillStyle='rgb('+data.rgb.map(x=>Math.round(clamp(x*light,0,255))).join(',')+')';
        ctx.fill(); ctx.strokeStyle=ctx.fillStyle; ctx.lineWidth=.7; ctx.stroke();
        if (poly.length===4 && (f.ring || f.meridian)) {
          ctx.strokeStyle='rgba(27,56,43,.27)'; ctx.lineWidth=.85; ctx.beginPath();
          ctx.moveTo(poly[0][0],poly[0][1]);
          if (f.ring) ctx.lineTo(poly[3][0],poly[3][1]);
          if (f.meridian) { ctx.moveTo(poly[0][0],poly[0][1]); ctx.lineTo(poly[1][0],poly[1][1]); }
          ctx.stroke();
        }
      }
    }
    if (data.unit==='mm') {
      const aim = Math.min(72,width/4)/scale;
      const power = 10**Math.floor(Math.log10(aim));
      const mm = ([5,2,1].find(n=>n*power<=aim) || 1)*power;
      const x=13,y=height-12;
      ctx.strokeStyle='#40544b'; ctx.lineWidth=1.5; ctx.beginPath();
      ctx.moveTo(x,y-4); ctx.lineTo(x,y); ctx.lineTo(x+mm*scale,y); ctx.lineTo(x+mm*scale,y-4); ctx.stroke();
      ctx.fillStyle='#344b3e'; ctx.font='12px system-ui,sans-serif'; ctx.fillText(mm+' mm',x,y-7);
    }
  }

  function makeViewer(host, data, alternatives, compact = false) {
    hosts.get(host)?.dispose();
    host.replaceChildren();
    if (!data || !positive(data.radius)) {
      host.textContent='当前记录缺少可绘制的形状数据。';
      return null;
    }
    const el = tag => document.createElement(tag);
    const title=el('strong'), canvas=el('canvas'), bar=el('div'), note=el('small');
    if (compact) host.append(canvas, bar);
    else host.append(title, canvas, bar, note);
    title.style.display='block'; note.style.display='block'; note.style.marginTop='4px';
    canvas.tabIndex=0; canvas.setAttribute('role','img');
    canvas.style.cssText='display:block;width:100%;height:var(--fruit-viewer-height,clamp(145px,30vw,220px));margin:6px 0;border-radius:7px;touch-action:none;cursor:grab';
    bar.style.cssText='display:flex;gap:6px;align-items:center;flex-wrap:wrap';
    let yaw, pitch, drag=null, frame=0, closed=false;
    function draw() { if (!closed) paint(canvas,data,yaw,pitch); }
    function queue() {
      if (!closed && !frame) frame=window.requestAnimationFrame(()=>{frame=0;draw();});
    }
    function reset() {
      yaw=data.kind==='cloud'?0:-.36; pitch=data.kind==='cloud'?0:.40; queue();
    }
    function rotate(dy,dp) {
      if (!finite(dy)||!finite(dp)) return;
      yaw=(yaw+dy)%TAU; pitch=clamp(pitch+dp,-Math.PI/2,Math.PI/2); queue();
    }
    function update() {
      title.textContent=data.title;
      note.textContent=data.note;
      canvas.setAttribute('aria-label',(compact ? '三维形状示意' : data.title)+'。拖动或用方向键旋转，Home 复位。');
      queue();
    }
    function button(text,fn) {
      const b=el('button'); b.type='button'; b.textContent=text; b.addEventListener('click',fn);
      b.style.cssText='font:inherit;font-size:14px;min-height:44px;padding:4px 9px;color:#294136;background:#f0f4ee;border:1px solid #c7d1c6;border-radius:6px'; bar.append(b);
      return b;
    }
    if (alternatives) {
      const other = button('',()=>{
        data=alternatives(data.shape); update(); other.textContent=data.shape==='ellipsoid'?'查看轮廓旋转体':'查看椭球';
      });
      other.textContent=data.shape==='ellipsoid'?'查看轮廓旋转体':'查看椭球';
    }
    button('复位',reset);
    if (!compact) {
      const guide=el('small'); guide.textContent='拖动旋转 · 方向键微调'; bar.append(guide);
    }
    canvas.addEventListener('pointerdown',e=>{
      if (drag || e.button!==0) return;
      drag={id:e.pointerId,x:e.clientX,y:e.clientY}; canvas.setPointerCapture(e.pointerId); canvas.style.cursor='grabbing';
    });
    canvas.addEventListener('pointermove',e=>{
      if (!drag || drag.id!==e.pointerId) return;
      rotate((e.clientX-drag.x)*.012,(drag.y-e.clientY)*.012); drag.x=e.clientX; drag.y=e.clientY;
    });
    function end(e) {
      if (!drag || drag.id!==e.pointerId) return;
      drag=null; canvas.style.cursor='grab';
      if (canvas.hasPointerCapture(e.pointerId)) canvas.releasePointerCapture(e.pointerId);
    }
    for (const name of ['pointerup','pointercancel','lostpointercapture']) canvas.addEventListener(name,end);
    canvas.addEventListener('keydown',e=>{
      const delta={ArrowLeft:[-.12,0],ArrowRight:[.12,0],ArrowUp:[0,.12],ArrowDown:[0,-.12]}[e.key];
      if (delta) {e.preventDefault();rotate(...delta);}
      if (e.key==='Home') {e.preventDefault();reset();}
    });
    function dispose() {
      closed=true; if(frame) window.cancelAnimationFrame(frame);
      viewers.delete(canvas); hosts.delete(host);
      if (canvas.parentElement===host) host.replaceChildren();
    }
    const api={draw,rotate,reset,dispose}; viewers.set(canvas,api); hosts.set(host,api);
    canvas.dataset.fruitSurface='1'; update(); reset(); return api;
  }

  function mount(host,instance,estimate,order,{compact=false}={}) {
    const initial=buildGeometry(instance,estimate,order);
    if (compact) return makeViewer(host,initial,null,true);
    if (!initial) return makeViewer(host,null);
    const choices={[initial.shape]:initial};
    const other=initial.shape==='revolved'?'ellipsoid':'revolved';
    const alternative=buildGeometry(instance,estimate,order,other);
    if (alternative?.shape===other) choices[other]=alternative;
    const toggle=choices.revolved && choices.ellipsoid ? shape=>choices[shape==='revolved'?'ellipsoid':'revolved'] : null;
    return makeViewer(host,initial,toggle);
  }
  function mountCloud(host,surface,{compact=false}={}) { return makeViewer(host,buildCloud(surface),null,compact); }
  const api={mount,mountCloud,buildGeometry,buildCloud};
  if (typeof module!=='undefined' && module.exports) module.exports=api;
  if (typeof window!=='undefined') {
    window.FruitMeshPreview=api;
    // Shared listeners only reference canvases currently attached to the document.
    function refresh() {
      window.requestAnimationFrame(()=>document.querySelectorAll('canvas[data-fruit-surface]').forEach(c=>viewers.get(c)?.draw()));
    }
    window.addEventListener('resize',refresh);
    document.addEventListener('toggle',refresh,true);
  }
})();
