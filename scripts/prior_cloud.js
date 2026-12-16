// Unfused, metric OpenCV camera samples. No external JS, model or mesh needed.
'use strict';
window.priorCloud = function ({$, api, bytes, getFrame, getCatalog}) {
  const panel = $('cloud'), canvas = $('cloudCanvas'), scope = $('scope');
  let draw, current, overview, generation = 0, touched = false;
  let yaw = 0, pitch = 0, center = [0, 0, 0], radius = 2, drag = null;
  function notice(message) {
    $('cloudNotice').textContent = message;
    $('cloudNotice').hidden = !message;
  }

  // Share a 20-byte record with nht_prior_cloud.py. The single-camera view
  // reuses the maps already downloaded for 2D, at every valid pixel.
  function backproject(f, scan) {
    const {w, h, K} = f, z = scan ? f.lidar : f.z;
    if (!z) return new Uint8Array(0);
    const xyz = new Float32Array(5*w*h), raw = new Uint8Array(xyz.buffer);
    let photo;
    if (!scan) {
      const c = document.createElement('canvas');
      c.width=w; c.height=h;
      const ctx=c.getContext('2d');
      ctx.drawImage(f.image, 0, 0);
      photo=ctx.getImageData(0,0,w,h).data;
    }
    let count=0;
    for (let i=0; i<z.length; i++) {
      const d=z[i];
      if (!(d>0)) continue;
      const p=5*count, j=20*count, k=4*i;
      xyz[p]=(i%w+.5-K[0][2])*d/K[0][0];
      xyz[p+1]=(Math.floor(i/w)+.5-K[1][2])*d/K[1][1];
      xyz[p+2]=d;
      if (!scan) {
        for (let a=0; a<3; a++) { raw[j+12+a]=photo[k+a]; raw[j+16+a]=f.n[k+a]; }
        raw[j+19]=f.conf ? f.conf[i] : 255;
      }
      count++;
    }
    return raw.subarray(0,20*count);
  }

  function cameras(views, reference) {
    const out=[];
    for (const v of views) {
      const {K,pose,w,h}=v;
      const origin=pose.slice(0,3).map(row=>row[3]);
      const corners=[[0,0],[w,0],[w,h],[0,h]].map(([x,y])=>
        pose.slice(0,3).map(row=>row[3]+.18*(row[0]*(x-K[0][2])/K[0][0]+row[1]*(y-K[1][2])/K[1][1]+row[2])));
      for(let a=0;a<4;a++) out.push(origin,corners[a],corners[a],corners[(a+1)%4]);
    }
    const array=new Float32Array(5*out.length), raw=new Uint8Array(array.buffer);
    out.forEach((pt,i)=>{
      array.set(pt,5*i);
      const v=views[Math.floor(i/16)];
      raw.set(v.index===reference?[123,255,210]:v.same_group===false?[185,146,245]:[145,178,234],20*i+12);
    });
    return raw;
  }

  function axes() {
    const s=Math.sin(yaw), c=Math.cos(yaw), u=Math.sin(pitch), v=Math.cos(pitch);
    return {right:[c,0,-s],up:[s*u,-v,c*u],forward:[s*v,u,c*v]};
  }
  function clipPlane() {
    // Focus lies at 50%. Scale the slice with the visible metric extent.
    const value=Number($('slice').value);
    return !value||$('regionBar').hidden?-1e10:(value-50)*radius*.024;
  }
  function setSlice(value) {
    $('slice').value=value;
    $('sliceOut').value=Number(value)?value+'%':'Off';
  }
  function renderer() {
    const gl=canvas.getContext('webgl',{alpha:false, antialias:true});
    if(!gl) throw Error('3D requires WebGL. Check hardware acceleration in your browser.');
    const program=gl.createProgram();
    function shader(type,src) {
      const obj=gl.createShader(type);
      gl.shaderSource(obj,src);
      gl.compileShader(obj);
      if(!gl.getShaderParameter(obj,gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(obj));
      gl.attachShader(program,obj);
    }
    shader(gl.VERTEX_SHADER,`
      attribute vec3 pos;
      attribute vec4 rgbView, normalRank;
      uniform vec3 center, right, up, forward;
      uniform vec2 scale;
      uniform float size, cutoff, nearCut;
      uniform int mode;
      varying lowp vec3 tint;
      void main() {
        vec3 p=pos-center;
        float z=dot(p, forward);
        gl_Position=vec4(scale*vec2(dot(p,right),dot(p,up)), z/(1.+abs(z)), 1.);
        gl_PointSize=size;
        float r=normalRank.w;
        tint=rgbView.rgb;
        if(mode==1) tint=normalRank.xyz;
        if(mode==2) {
          float id=floor(rgbView.w*255.+.5);
          tint=id==0.?vec3(.31,1.,.79):.54+.42*cos(id*2.4+vec3(0.,2.09,4.19));
        }
        if(mode==3) tint=mix(mix(vec3(.19,.14,.38),vec3(.07,.62,.61),min(1.,2.*r)),
                              vec3(1.,.96,.59),max(0.,2.*r-1.));
        if(mode==4) tint=vec3(1.,.56,.16);
        if(z<nearCut || (mode<4 && r<cutoff)) gl_Position=vec4(2.,2.,2.,1.);
      }`);
    shader(gl.FRAGMENT_SHADER,`
      precision mediump float;
      varying lowp vec3 tint;
      void main() { gl_FragColor=vec4(tint,1.); }`);
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program,gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
    gl.useProgram(program);
    const loc=name=>gl.getUniformLocation(program,name);
    const position=gl.getAttribLocation(program,'pos'), rgb=gl.getAttribLocation(program,'rgbView');
    const normal=gl.getAttribLocation(program,'normalRank');
    for (const i of [position,rgb,normal]) gl.enableVertexAttribArray(i);
    gl.clearColor(.028,.043,.066,1);
    gl.enable(gl.DEPTH_TEST);
    const buffers=[gl.createBuffer(),gl.createBuffer(),gl.createBuffer()];
    const uploaded=[null,null,null];
    return function() {
      if(panel.hidden) return;
      const dpr=Math.min(2,devicePixelRatio||1), w=canvas.clientWidth, h=canvas.clientHeight;
      if(!w||!h) return;
      if(canvas.width!==Math.round(w*dpr)||canvas.height!==Math.round(h*dpr)) {
        canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);
      }
      gl.viewport(0,0,canvas.width,canvas.height);
      gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
      if(!current) return;
      const unit=Math.min(w,h)/(2*radius);
      const target=100/unit, decade=Math.pow(10,Math.floor(Math.log10(target)));
      const m=decade*(target/decade>=5?5:target/decade>=2?2:1);
      $('ruler').textContent=m>=1?m+' m':Number((100*m).toPrecision(3))+' cm';
      $('scaleBar').style.width=(unit*m)+'px';
      gl.uniform2f(loc('scale'),2*unit/w,2*unit/h);
      gl.uniform3fv(loc('center'),center);
      for(const [name,axis] of Object.entries(axes())) gl.uniform3fv(loc(name),axis);
      gl.uniform1f(loc('cutoff'),Number($('drop').value)/100);
      gl.uniform1f(loc('nearCut'),clipPlane());
      function layer(i,mode,show,size) {
        const data=current.layers[i];
        if(!data.length) return;
        gl.bindBuffer(gl.ARRAY_BUFFER,buffers[i]);
        const prior=uploaded[i];
        // The all-view buffer grows by one batch at a time. Upload only
        // its new suffix while the user is free to orbit and zoom.
        if(prior?.buffer!==data.buffer) {
          gl.bufferData(gl.ARRAY_BUFFER,data.buffer.byteLength,gl.DYNAMIC_DRAW);
          gl.bufferSubData(gl.ARRAY_BUFFER,0,data);
        } else if(prior.length<data.length) {
          gl.bufferSubData(gl.ARRAY_BUFFER,prior.length,data.subarray(prior.length));
        }
        uploaded[i]=data;
        if(!show) return;
        gl.vertexAttribPointer(position,3,gl.FLOAT,false,20,0);
        gl.vertexAttribPointer(rgb,4,gl.UNSIGNED_BYTE,true,20,12);
        gl.vertexAttribPointer(normal,4,gl.UNSIGNED_BYTE,true,20,16);
        gl.uniform1f(loc('size'),size*dpr);
        gl.uniform1i(loc('mode'),mode);
        const selector=current.kind==='detail'?'detailViews':current.kind==='group'?'groupViews':null;
        const view=i===0 && selector ? current.views[Number($(selector).value)] : null;
        gl.drawArrays(i===2?gl.LINES:gl.POINTS,view?.start||0,view?view.count:data.length/20);
      }
      const size=Number($('dot').value);
      layer(0,Number($('colorBy').value),$('pred').checked,size);
      layer(1,4,$('scan3d').checked,size+1);
      gl.disable(gl.DEPTH_TEST);
      layer(2,5,$('frusta').checked,1);
      gl.enable(gl.DEPTH_TEST);
    };
  }

  function fit() {
    if(!current) return;
    // Resist isolated extreme Z outliers while allowing zoom out to all samples.
    const data=current.layers[0].length?current.layers[0]:current.layers[1];
    if(!data.length) { draw();return; }
    const xyz=new Float32Array(data.buffer,data.byteOffset,data.length/4);
    const step=5*Math.max(1,Math.floor(xyz.length/50000)), ranges=[];
    for(let axis=0;axis<3;axis++){
      const vals=[];
      for(let i=axis;i<xyz.length;i+=step) vals.push(xyz[i]);
      vals.sort((a,b)=>a-b);
      const lo=vals[Math.floor(vals.length*.005)], hi=vals[Math.floor(vals.length*.995)];
      center[axis]=(lo+hi)/2;
      ranges.push(hi-lo);
    }
    radius=Math.max(.05,.55*Math.hypot(...ranges));
    draw();
  }

  // Start with cameras spread over the whole trajectory. Each later pass
  // fills the gaps, even if the exporter publishes frames out of order.
  function batches(ids,reference) {
    const rest=ids.filter(i=>i!==reference), stride=Math.max(1,Math.ceil(rest.length/31));
    const order=ids.includes(reference)?[reference]:[];
    for(let start=0;start<stride;start++)
      for(let i=start;i<rest.length;i+=stride) order.push(rest[i]);
    const result=[];
    for(let j=0;j<order.length;j+=32) result.push(order.slice(j,j+32));
    return result;
  }
  function progress(state) {
    const cat=getCatalog(), total=cat.total, n=state.views.length;
    $('streamProgress').max=total; $('streamProgress').value=n;
    $('streamProgress').hidden=n>=total;
    $('cloudInfo').textContent=n.toLocaleString()+' / '+total.toLocaleString()+' training views · '+
      (state.layers[0].length/20).toLocaleString()+' points'+
      (state.empty?' · '+state.empty+' empty maps':'')+(n===cat.available.length&&n<total?' · waiting for more maps':'');
  }
  function displayOverview(state) {
    current=state;
    $('regionBar').hidden=false;
    $('backAll').hidden=$('inspectArea').hidden=true;
    $('areaHelp').textContent='Double-click a surface to compare denser predictions there.';
    $('cloudHint').textContent='Drag to orbit · Shift-drag to pan · Scroll to zoom · R to fit';
    $('cloudNote').textContent='Every available training map contributes samples at its saved group scale. Camera colors repeat after 255 views. Orange shows the whole scan sampled for display.';
    $('scan3d').disabled=!getCatalog().lidar;
    if(!getCatalog().lidar) $('scan3d').checked=false;
    notice(state.layers[0].length?'':'Reading training maps…');
    progress(state);draw();
  }
  async function addScan(state) {
    if(!getCatalog().lidar||state.scanPending||state.layers[1].length||!$('scan3d').checked) return;
    state.scanPending=true;
    try{
      const result=await api('frame',{index:state.frame.index,cloud:'scan'});
      if(result.scan)state.layers[1]=bytes(result.scan);
      if(current===state) draw();
    }catch(e){if(current===state)$('areaHelp').textContent=e.message}
    finally{state.scanPending=false}
  }
  async function stream(state) {
    if(state.running||panel.hidden||current!==state) return;
    state.running=true;
    try {
      while(overview===state && current===state && !panel.hidden) {
        const missing=getCatalog().available.filter(i=>!state.seen.has(i));
        if(!missing.length) break;
        for(const indices of batches(missing,state.frame.index)) {
          if(overview!==state || current!==state || panel.hidden) return;
          const result=await api('frame',{index:state.frame.index,cloud:'all',indices});
          if(overview!==state) return;
          const points=bytes(result.points), count=state.layers[0].length/20;
          if(!state.storage) {
            const capacity=result.budget*getCatalog().total;
            state.storage=new Uint8Array(20*capacity);
            state.lines=new Uint8Array(20*16*getCatalog().total);
          }
          if(result.views.length!==indices.length || result.views.some((v,i)=>v.index!==indices[i]))
            throw Error('Camera batch changed. Refresh the overview.');
          state.storage.set(points,count*20);
          state.layers[0]=state.storage.subarray(0,count*20+points.length);
          state.lines.set(cameras(result.views,state.frame.index),state.layers[2].length);
          for(const v of result.views) {
            v.start+=count;
            state.views.push(v);state.seen.add(v.index);
            if(!v.count)state.empty++;
          }
          state.layers[2]=state.lines.subarray(0,state.views.length*16*20);
          if(current!==state || panel.hidden) return;
          progress(state);
          notice(state.layers[0].length?'':state.views.length===getCatalog().available.length?
            'No valid depth points in available maps.':'Reading training maps…');
          if(!touched && (state.views.length<=128 || state.views.length===getCatalog().available.length)) fit();
          else draw();
        }
      }
    }catch(e){
      if(current===state) $('areaHelp').textContent='Stream stopped. '+e.message+' Use Refresh cloud to retry.';
    }finally{state.running=false}
  }
  function allViews(f,refresh) {
    if(!overview||overview.frame.index!==f.index||refresh){
      overview={kind:'all',frame:f,seen:new Set(),views:[],empty:0,running:false,
                layers:[new Uint8Array(),new Uint8Array(),new Uint8Array()]};
      yaw=-.4;pitch=.64;touched=false;setSlice(0);
      $('frusta').checked=false;
    }
    overview.frame=f;
    displayOverview(overview);
    stream(overview);
    addScan(overview);
  }

  // Orthographic picking uses the exact orbit transform and confidence cut.
  // The center of the closest visible splat anchors the metric detail sphere.
  function pick(x,y) {
    const data=current.layers[0], xyz=new Float32Array(data.buffer,0,data.length/4);
    const {right,up,forward}=axes(), unit=Math.min(canvas.clientWidth,canvas.clientHeight)/(2*radius);
    const px=x-canvas.clientWidth/2, py=canvas.clientHeight/2-y;
    const threshold=Number($('drop').value)*2.55, near=clipPlane();
    let nearest=Infinity, best=-1, distance=100;
    for(let i=0;i<xyz.length;i+=5){
      if(data[4*i+19]<threshold)continue;
      const a=xyz[i]-center[0],b=xyz[i+1]-center[1],c=xyz[i+2]-center[2];
      const dx=unit*(a*right[0]+c*right[2])-px;
      if(Math.abs(dx)>10)continue;
      const dy=unit*(a*up[0]+b*up[1]+c*up[2])-py,d=dx*dx+dy*dy;
      const z=a*forward[0]+b*forward[1]+c*forward[2];
      if(z<near)continue;
      if((d<=4&&distance<=4)?z<nearest:d<distance){best=i;nearest=z;distance=d}
    }
    return best<0?null:Array.from(xyz.subarray(best,best+3));
  }
  function nearby(state,point,r) {
    const data=state.layers[0], xyz=new Float32Array(data.buffer,0,data.length/4);
    const candidates=[];
    for(const view of state.views) {
      let count=0;
      for(let i=5*view.start,end=i+5*view.count;i<end;i+=5) {
        const dx=xyz[i]-point[0],dy=xyz[i+1]-point[1],dz=xyz[i+2]-point[2];
        if(dx*dx+dy*dy+dz*dz<=r*r) count++;
      }
      if(count) {
        const origin=view.pose.slice(0,3).map(row=>row[3]);
        const ray=origin.map((x,j)=>x-point[j]), length=Math.max(.001,Math.hypot(...ray));
        candidates.push({index:view.index,count,direction:ray.map(d=>d/length),separation:2});
      }
    }
    // Prefer substantial overlap, with angular diversity across revisits.
    const result=[];
    while(candidates.length&&result.length<24) {
      let best=-1,score=-1;
      for(const [j,v] of candidates.entries()) {
        const rank=Math.sqrt(v.count)*(.08+Math.sqrt(v.separation));
        if(rank>score){best=j;score=rank}
      }
      const [v]=candidates.splice(best,1);
      result.push(v.index);
      for(const other of candidates) {
        const dot=v.direction.reduce((d,x,k)=>d+x*other.direction[k],0);
        other.separation=Math.min(other.separation,Math.max(0,1-dot));
      }
    }
    return result;
  }
  function restoreOverview(){
    if(!overview)return;
    generation++;
    if(overview.orbit) {
      ({center,yaw,pitch,radius}=overview.orbit);
      setSlice(overview.orbit.slice);
      overview.orbit=null;
    }
    displayOverview(overview);stream(overview);addScan(overview);
  }
  async function inspect(point) {
    if(!point){$('areaHelp').textContent='Double-click a visible WorldMirror point.';return}
    const r=Number($('detailRadius').value),state=overview, id=++generation;
    const indices=nearby(state,point,r);
    if(!indices.length){$('areaHelp').textContent='No cameras found here. Increase the detail radius.';return}
    if(!state.orbit) state.orbit={center:center.slice(),radius,pitch,yaw,slice:$('slice').value};
    $('backAll').hidden=false;
    $('streamProgress').hidden=true;
    current=null;
    notice('Reading full-resolution maps from '+indices.length+' views…');
    try {
      const result=await api('frame',{index:state.frame.index,indices,cloud:'detail',center:point,radius:r});
      if(id!==generation||state!==overview||panel.hidden)return;
      const points=bytes(result.points), scan=result.scan?bytes(result.scan):new Uint8Array(0);
      const views=result.views;
      current={layers:[points,scan,cameras(views,state.frame.index)],frame:state.frame,kind:'detail',views,target:point};
      $('detailViews').replaceChildren(new Option('All local views','-1'));
      views.forEach((v,i)=>{
        if(v.count)$('detailViews').add(new Option(v.name+' · '+v.count.toLocaleString(),String(i)));
      });
      $('inspectArea').hidden=false;
      $('areaHelp').textContent='Isolate a camera or switch to By camera to check alignment.';
      $('cloudInfo').textContent=views.filter(v=>v.count).length+' contributing views · '+(points.length/20).toLocaleString()+' points · '+r+' m radius';
      $('cloudNote').textContent='Local samples come from up to 24 overlapping training maps with different viewing directions. Orange shows scan points in this same region. No averaging or fusion.';
      $('scan3d').disabled=!scan.length;
      center=point.slice();radius=r*1.1;setSlice(0);
      notice(points.length?'':'No depth points inside the region. Try a larger radius.');
      draw();
    }catch(e){if(id===generation){restoreOverview();$('areaHelp').textContent=e.message}}
  }
  canvas.ondblclick=e=>{
    if(current?.kind==='all' && $('pred').checked)inspect(pick(e.offsetX,e.offsetY));
  };
  $('detailRadius').onchange=()=>{if(current?.kind==='detail')inspect(current.target)};
  $('backAll').onclick=restoreOverview;
  $('detailViews').onchange=()=>draw?.();
  $('groupViews').onchange=()=>draw?.();
  $('showContext').onchange=()=>load();
  $('slice').oninput=()=>{touched=true;setSlice($('slice').value);draw?.()};
  $('scan3d').onchange=()=>{if(current?.kind==='all')addScan(current)};

  async function load(refresh=false) {
    const f=getFrame(), id=++generation, kind=scope.value;
    if(panel.hidden||!f) return;
    notice('Loading '+scope.selectedOptions[0].textContent.toLowerCase()+'…');
    $('cloudInfo').textContent='';$('cloudHint').textContent='';
    $('regionBar').hidden=$('streamProgress').hidden=true;
    $('passBar').hidden=kind!=='group';
    $('groupViews').hidden=true;
    current=null;
    try {
      if(!draw) draw=renderer();
      if(kind==='all') {allViews(f,refresh);return}
      draw();
      const single=kind==='one';
      const mode=kind==='group'&&!$('showContext').checked?'pass':kind;
      const res=single?null:await api('frame',{index:f.index,cloud:mode});
      if(generation!==id||panel.hidden||getFrame()!==f) return;
      const prediction=single?backproject(f,false):bytes(res.points);
      const views=single?[{index:f.index,w:f.w,h:f.h,K:f.K,pose:[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]}]:res.views;
      const scan=backproject(f,true);
      $('scan3d').disabled=!scan.length;
      if (!scan.length) $('scan3d').checked=false;
      current={layers:[prediction,scan,cameras(res?.inputs||views,f.index)],frame:f,kind,views};
      if(kind==='group'){
        const list=$('groupViews');
        list.replaceChildren(new Option('All displayed predictions','-1'));
        views.forEach((v,i)=>list.add(new Option(v.name+(v.same_group?' · target':' · other group'),String(i))));
        list.hidden=false;
      }
      $('cloudInfo').textContent=(prediction.length/20).toLocaleString()+' points · '+views.length+
        (views.length===1?' view':' views')+(res?.pending?' · '+res.pending+' pending':'')+' · group-aligned';
      $('cloudHint').textContent='Drag to orbit · Shift-drag to pan · Scroll to zoom · R to fit';
      $('cloudNote').textContent=(single?'All valid pixels in the selected map. ':kind==='group'?
        res.inputs.length+' camera inputs · '+res.same_group+' saved target maps from this group · '+
        (views.length-res.same_group)+' other-group maps displayed. Mint marks the selected camera, blue marks other targets and purple marks inputs without a saved target here. ':
        kind==='scene'?'Overview sampled across up to 96 ready training views and the selected view. ':
        'Selected map and available nearby training views. ')+
        'The orange overlay uses the selected camera’s projected LiDAR. Confidence rank is relative to each image. Front, side and top are relative to the selected camera.';
      notice(prediction.length?'':'No valid predictions for these cameras.');
      yaw=single?-.32:-.52; pitch=single?.18:.36;
      fit();
    } catch(e) { if(id===generation) notice(e.message); }
  }
  function toggle(on) {
    panel.hidden=!on;
    $('mapsPanel').hidden=on; $('tools').hidden=on;
    $('cloudTab').classList.toggle('on',on); $('mapsTab').classList.toggle('on',!on);
    if(!on) { generation++;return; }
    if(current?.frame===getFrame() && (current?.kind===scope.value||current?.kind==='detail')) {
      draw();if(current===overview) stream(overview);
    }
    else load();
  }
  $('mapsTab').onclick=()=>toggle(false);$('cloudTab').onclick=()=>toggle(true);
  $('fit3d').onclick=()=>{touched=true;setSlice(0);fit()};
  $('reload3d').onclick=()=>load(true);
  scope.onchange=()=>load();
  for(const [key,a,b] of [['front',0,0],['side',Math.PI/2,0],['top',0,Math.PI/2]]) {
    $(key).onclick=()=>{touched=true;yaw=a; pitch=b;draw?.()};
  }
  for(const key of ['dot','drop','scan3d','pred','frusta','colorBy']) {
    $(key).oninput=()=>{$('cut').value=$('drop').value+'%';draw?.()};
  }
  const pan=(dx,dy)=>{
    const {right,up}=axes(), step=2*radius/Math.min(canvas.clientWidth,canvas.clientHeight);
    center=center.map((v,j)=>v+step*(dy*up[j]-dx*right[j]));
  };
  canvas.oncontextmenu=e=>e.preventDefault();
  canvas.onpointerdown=e=>{
    touched=true;drag={x:e.clientX,y:e.clientY,id:e.pointerId,pan:e.shiftKey||e.button===2};
    canvas.setPointerCapture(e.pointerId);
  };
  canvas.onlostpointercapture=()=>{drag=null};
  canvas.onpointermove=e=>{
    if(!drag||e.pointerId!==drag.id)return;
    const x=e.clientX-drag.x,y=e.clientY-drag.y;
    drag.x=e.clientX;drag.y=e.clientY;
    if(drag.pan)pan(x,y);
    else{yaw-=x*.008;pitch+=y*.008}
    draw?.();
  };
  canvas.addEventListener('wheel',e=>{
    e.preventDefault();
    touched=true;const next=Math.min(1e4,Math.max(.004,radius*Math.exp(Math.max(-2,Math.min(2,e.deltaY*.0015)))));
    pan((e.offsetX-canvas.clientWidth/2)*(next/radius-1),(e.offsetY-canvas.clientHeight/2)*(next/radius-1));
    radius=next;draw?.();
  },{passive:false});
  new ResizeObserver(()=>draw?.()).observe(canvas);
  return {available() {
    if(current?.kind==='all'&&!panel.hidden)stream(current);
    if(current?.kind==='group'&&!panel.hidden&&current.frame.joint)load();
  },changed() {
    scope.querySelector('[value="group"]').disabled=!getFrame()?.joint;
    if(scope.value==='group'&&!getFrame()?.joint)scope.value='one';
    if(current&&scope.value==='all'&&current.frame.index===getFrame().index) {
      current.frame=getFrame();
      if(current.kind==='all'&&!panel.hidden) stream(current);
    } else load();
  }};
};
