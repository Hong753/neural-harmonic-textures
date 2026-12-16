// Unfused, metric OpenCV camera samples. No external JS, model or mesh needed.
'use strict';
window.priorCloud = function ({$, api, bytes, getFrame}) {
  const panel = $('cloud'), canvas = $('cloudCanvas'), scope = $('scope');
  let draw, current, generation = 0;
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

  function cameras(views) {
    const out=[];
    for (const [i,v] of views.entries()) {
      const {K,pose,w,h}=v;
      const origin=pose.slice(0,3).map(row=>row[3]);
      const corners=[[0,0],[w,0],[w,h],[0,h]].map(([x,y])=>
        pose.slice(0,3).map(row=>row[3]+.18*(row[0]*(x-K[0][2])/K[0][0]+row[1]*(y-K[1][2])/K[1][1]+row[2])));
      for(let a=0;a<4;a++) out.push(origin,corners[a],corners[a],corners[(a+1)%4]);
    }
    const array=new Float32Array(5*out.length), raw=new Uint8Array(array.buffer);
    out.forEach((pt,i)=>{
      array.set(pt,5*i);
      raw.set(i<16?[123,255,210]:[145,178,234],20*i+12);
    });
    return raw;
  }

  function axes() {
    const s=Math.sin(yaw), c=Math.cos(yaw), u=Math.sin(pitch), v=Math.cos(pitch);
    return {right:[c,0,-s],up:[s*u,-v,c*u],forward:[s*v,u,c*v]};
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
      uniform float size, cutoff;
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
        if(mode<4 && r<cutoff) gl_Position=vec4(2.,2.,2.,1.);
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
    let last=null;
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
      function layer(i,mode,show,size) {
        const data=current.layers[i];
        if(!data.length) return;
        gl.bindBuffer(gl.ARRAY_BUFFER,buffers[i]);
        if(current!==last) gl.bufferData(gl.ARRAY_BUFFER,data,gl.STATIC_DRAW);
        if(!show) return;
        gl.vertexAttribPointer(position,3,gl.FLOAT,false,20,0);
        gl.vertexAttribPointer(rgb,4,gl.UNSIGNED_BYTE,true,20,12);
        gl.vertexAttribPointer(normal,4,gl.UNSIGNED_BYTE,true,20,16);
        gl.uniform1f(loc('size'),size*dpr);
        gl.uniform1i(loc('mode'),mode);
        gl.drawArrays(i===2?gl.LINES:gl.POINTS,0,data.length/20);
      }
      const size=Number($('dot').value);
      layer(0,Number($('colorBy').value),$('pred').checked,size);
      layer(1,4,$('scan3d').checked,size+1);
      gl.disable(gl.DEPTH_TEST);
      layer(2,5,$('frusta').checked,1);
      gl.enable(gl.DEPTH_TEST);
      last=current;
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

  async function load() {
    const f=getFrame(), id=++generation, kind=scope.value;
    if(panel.hidden||!f) return;
    notice('Loading '+scope.selectedOptions[0].textContent.toLowerCase()+'…');
    $('cloudInfo').textContent='';$('cloudHint').textContent='';
    current=null;
    try {
      if(!draw) draw=renderer();
      draw();
      const single=kind==='one';
      const res=single?null:await api('frame',{index:f.index,cloud:kind});
      if(generation!==id||panel.hidden||getFrame()!==f) return;
      const prediction=single?backproject(f,false):bytes(res.points);
      const views=single?[{w:f.w,h:f.h,K:f.K,pose:[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]}]:res.views;
      const scan=backproject(f,true);
      $('scan3d').disabled=!scan.length;
      if (!scan.length) $('scan3d').checked=false;
      current={layers:[prediction,scan,cameras(views)],frame:f,kind};
      $('cloudInfo').textContent=(prediction.length/20).toLocaleString()+' points · '+views.length+
        (views.length===1?' view':' views')+(res?.pending?' · '+res.pending+' pending':'')+' · group-aligned';
      $('cloudHint').textContent='Drag to orbit · Shift-drag to pan · Scroll to zoom · R to fit';
      $('cloudNote').textContent=(single?'All valid pixels in the selected map. ':kind==='group'?
        'Saved predictions for the selected camera’s joint inputs. Other views may have been saved from different groups. ':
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
    if(current?.frame===getFrame() && current?.kind===scope.value) draw();
    else load();
  }
  $('mapsTab').onclick=()=>toggle(false);$('cloudTab').onclick=()=>toggle(true);
  $('fit3d').onclick=fit;
  $('reload3d').onclick=scope.onchange=load;
  for(const [key,a,b] of [['front',0,0],['side',Math.PI/2,0],['top',0,Math.PI/2]]) {
    $(key).onclick=()=>{yaw=a; pitch=b;draw?.()};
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
    drag={x:e.clientX,y:e.clientY,id:e.pointerId,pan:e.shiftKey||e.button===2};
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
    const next=Math.min(1e4,Math.max(.004,radius*Math.exp(Math.max(-2,Math.min(2,e.deltaY*.0015)))));
    pan((e.offsetX-canvas.clientWidth/2)*(next/radius-1),(e.offsetY-canvas.clientHeight/2)*(next/radius-1));
    radius=next;draw?.();
  },{passive:false});
  new ResizeObserver(()=>draw?.()).observe(canvas);
  return {changed() {
    scope.querySelector('[value="group"]').disabled=!getFrame()?.joint;
    if(scope.value==='group'&&!getFrame()?.joint)scope.value='one';
    load();
  }};
};
