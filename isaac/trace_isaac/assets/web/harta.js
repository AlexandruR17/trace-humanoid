// Harta 3D: puncte scanate, drumul, victimele, salvatorii și drona, desenate cu WebGL
const $=i=>document.getElementById(i),cv=$('c'),gl=cv.getContext('webgl',{antialias:true});
const MAX=150000,data=new Float32Array(MAX*4);let n=0,S={};
const prog=(v,f)=>{const p=gl.createProgram();for(const[t,s]of[[gl.VERTEX_SHADER,v],[gl.FRAGMENT_SHADER,f]]){const h=gl.createShader(t);gl.shaderSource(h,s);gl.compileShader(h);gl.attachShader(p,h)}gl.linkProgram(p);return p};
// puncte: culoarea după înălțime pentru robot, albastru-gri pentru dronă; cele noi apar luminoase
const P=prog(`attribute vec4 a;uniform mat4 m;uniform float s,total;attribute float id;varying vec3 c;
void main(){vec4 p=m*vec4(a.xyz,1.);gl_Position=p;gl_PointSize=clamp(s/p.w,1.5,7.);float h=clamp(a.z/2.5,0.,1.);
vec3 r=h<.5?mix(vec3(.16,.45,.62),vec3(.35,.78,.66),h*2.):mix(vec3(.35,.78,.66),vec3(.97,.87,.55),h*2.-1.);
c=mix(r,vec3(.34,.40,.48)+.10*clamp(a.z/12.,0.,1.),a.w);c=mix(c,vec3(1.),.6*clamp(1.-(total-id)/900.,0.,1.));}`,
`precision mediump float;varying vec3 c;void main(){vec2 q=gl_PointCoord-.5;if(dot(q,q)>.25)discard;gl_FragColor=vec4(c,1.);}`);
const L=prog(`attribute vec3 a;uniform mat4 m;void main(){gl_Position=m*vec4(a,1.);}`,`precision mediump float;uniform vec4 k;void main(){gl_FragColor=k;}`);
const pb=gl.createBuffer(),ib=gl.createBuffer(),lb=gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER,pb);gl.bufferData(gl.ARRAY_BUFFER,data.byteLength,gl.DYNAMIC_DRAW);
gl.bindBuffer(gl.ARRAY_BUFFER,ib);gl.bufferData(gl.ARRAY_BUFFER,Float32Array.from({length:MAX},(_,i)=>i),gl.STATIC_DRAW);
const P_=Object.fromEntries(['m','s','total'].map(k=>[k,gl.getUniformLocation(P,k)])),L_=Object.fromEntries(['m','k'].map(k=>[k,gl.getUniformLocation(L,k)]));
const aA=gl.getAttribLocation(P,'a'),aI=gl.getAttribLocation(P,'id'),aL=gl.getAttribLocation(L,'a');
const cam={yaw:-2.35,pitch:.62,d:15,t:[-15,0,.5],mode:'follow'};let want={...cam,t:[...cam.t]};
const mul=(a,b)=>{const o=new Float32Array(16);for(let c=0;c<4;c++)for(let r=0;r<4;r++)for(let k=0;k<4;k++)o[c*4+r]+=a[k*4+r]*b[c*4+k];return o};
function matrix(){const cp=Math.cos(cam.pitch),e=[cam.t[0]+cam.d*cp*Math.cos(cam.yaw),cam.t[1]+cam.d*cp*Math.sin(cam.yaw),cam.t[2]+cam.d*Math.sin(cam.pitch)];
const nz=v=>{const l=Math.hypot(...v);return v.map(x=>x/l)},X=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]],D=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const z=nz(e.map((v,i)=>v-cam.t[i])),x=nz(X([0,0,1],z)),y=X(z,x),V=[x[0],y[0],z[0],0,x[1],y[1],z[1],0,x[2],y[2],z[2],0,-D(x,e),-D(y,e),-D(z,e),1];
const f=1/Math.tan(.42),as=cv.width/cv.height,N=.1,F=200;return mul([f/as,0,0,0,0,f,0,0,0,0,(F+N)/(N-F),-1,0,0,2*F*N/(N-F),0],V)}
const line=(pts,mode,col,m)=>{gl.useProgram(L);gl.bindBuffer(gl.ARRAY_BUFFER,lb);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(pts),gl.DYNAMIC_DRAW);gl.enableVertexAttribArray(aL);gl.vertexAttribPointer(aL,3,gl.FLOAT,false,0,0);gl.uniformMatrix4fv(L_.m,false,m);gl.uniform4fv(L_.k,col);gl.drawArrays(mode,0,pts.length/3)};
const tags={};function tag(id,text,color,p,m){let e=tags[id];if(!e){e=tags[id]=document.createElement('div');e.className='tag';$('map').append(e)}
const w=m[3]*p[0]+m[7]*p[1]+m[11]*p[2]+m[15],x=(m[0]*p[0]+m[4]*p[1]+m[8]*p[2]+m[12])/w,y=(m[1]*p[0]+m[5]*p[1]+m[9]*p[2]+m[13])/w;
e.hidden=w<0||Math.abs(x)>1||Math.abs(y)>1;if(e.textContent!==text)e.textContent=text;e.style.color=color;e.style.left=(x+1)/2*cv.clientWidth+'px';e.style.top=(1-y)/2*cv.clientHeight+'px'}
const disc=(x,y,r,z=.03)=>{const o=[x,y,z];for(let i=0;i<=28;i++)o.push(x+r*Math.cos(i*Math.PI/14),y+r*Math.sin(i*Math.PI/14),z);return o};
function arrow([x,y,a],s=1){const c=Math.cos(a),d=Math.sin(a),q=(u,v)=>[x+s*(u*c-v*d),y+s*(u*d+v*c),.05];return[...q(.5,0),...q(-.3,.28),...q(-.15,0),...q(.5,0),...q(-.15,0),...q(-.3,-.28)]}
function draw(){requestAnimationFrame(draw);if(!cv.clientWidth)return;const r=devicePixelRatio||1,w=cv.clientWidth*r|0,h=cv.clientHeight*r|0;if(cv.width!==w||cv.height!==h){cv.width=w;cv.height=h}
const R=S.robot;if(cam.mode==='follow'&&R)want.t=[R[0]+.8,R[1],.6];
for(const k of['yaw','pitch','d'])cam[k]+=.12*(want[k]-cam[k]);for(let i=0;i<3;i++)cam.t[i]+=.08*(want.t[i]-cam.t[i]);
const m=matrix();gl.viewport(0,0,w,h);gl.clearColor(.031,.078,.137,1);gl.clear(16640);gl.enable(gl.DEPTH_TEST);
gl.useProgram(P);gl.bindBuffer(gl.ARRAY_BUFFER,pb);gl.enableVertexAttribArray(aA);gl.vertexAttribPointer(aA,4,gl.FLOAT,false,0,0);
gl.bindBuffer(gl.ARRAY_BUFFER,ib);gl.enableVertexAttribArray(aI);gl.vertexAttribPointer(aI,1,gl.FLOAT,false,0,0);
gl.uniformMatrix4fv(P_.m,false,m);gl.uniform1f(P_.s,h*.055);gl.uniform1f(P_.total,n);gl.drawArrays(gl.POINTS,0,n);gl.disableVertexAttribArray(aI);
gl.disable(gl.DEPTH_TEST);if(S.drum?.length>1)line(S.drum.flatMap(p=>[p[0],p[1],.04]),gl.LINE_STRIP,[1,.54,.24,1],m);
for(const v of S.victime||[]){const col=v.preluat?[.25,.71,.42,1]:[1,.83,0,1];line(disc(v.x,v.y,.45),gl.TRIANGLE_FAN,col,m);tag('v'+v.nr,`Victima ${v.nr}${v.preluat?', preluată':v.prioritate?', '+v.prioritate:''}`,v.preluat?'#6fd896':'#ffd43b',[v.x,v.y,.6],m)}
(S.salvatori||[]).forEach((p,i)=>{line(disc(p[0],p[1],.25),gl.TRIANGLE_FAN,[.90,.28,.30,1],m);if(S.rezultat){if(tags['s'+i])tags['s'+i].hidden=true}else tag('s'+i,`Salvator ${i+1}`,'#ff8b8e',[p[0],p[1],1.1],m)});
if(S.slab){const a=S.slab.x0,b=S.slab.x1;line([a,-2.5,.05,b,-2.5,.05,b,2.5,.05,a,-2.5,.05,b,2.5,.05,a,2.5,.05],gl.TRIANGLES,[.90,.28,.30,.9],m);tag('w','Acoperiș lăsat, văzut de dronă','#ff8b8e',[(a+b)/2,2.5,.3],m)}
if(S.drona){const d=S.drona,to=S.salvatori?.length?S.salvatori[0]:R;if(to&&S.treaba?.startsWith('releu'))line([...d,to[0],to[1],.6],gl.LINES,[.49,.77,1,1],m);tag('d',`Dronă: ${S.treaba||''}`,'#7cc4ff',d,m)}else if(tags.d)tags.d.hidden=true;
const B=S.bord;if(B?.placa)line(disc(B.placa.x,B.placa.y,.16),gl.TRIANGLE_FAN,[.49,.77,1,1],m),tag('n','Accelerometru',  '#7cc4ff',[B.placa.x,B.placa.y,.2],m);
if(R){line(arrow(R,1.1),gl.TRIANGLES,[1,.54,.24,1],m);tag('r','TRACE','#ffab73',[R[0],R[1],0],m);tags.r.classList.add('low')}}
requestAnimationFrame(draw);
const mode=k=>{cam.mode=k;for(const b of['follow','whole','top'])$(b).setAttribute('aria-pressed',b===k);if(k==='whole')Object.assign(want,{t:[0,0,1.5],d:36,pitch:.6});if(k==='top')Object.assign(want,{t:[R0(),0,0],d:30,pitch:1.5,yaw:-1.5708});if(k==='follow')Object.assign(want,{d:13,pitch:.72})},R0=()=>S.robot&&S.robot[0]>-3?4:-3;
for(const k of['follow','whole','top'])$(k).onclick=()=>mode(k);
let drag=null;cv.onpointerdown=e=>{drag=[e.clientX,e.clientY];cv.setPointerCapture(e.pointerId)};cv.onpointerup=()=>drag=null;
cv.onpointermove=e=>{if(!drag)return;want.yaw-=(e.clientX-drag[0])*.006;want.pitch=Math.min(1.55,Math.max(.08,want.pitch+(e.clientY-drag[1])*.005));drag=[e.clientX,e.clientY]};
cv.addEventListener('wheel',e=>{e.preventDefault();want.d=Math.min(80,Math.max(3,want.d*Math.exp(e.deltaY*.001)))},{passive:false});
function addPoints(from,p){if(from!==n)n=0;const k=p.length/4;if(!k)return;for(let i=0;i<p.length;i++)data[n*4+i]=i%4===3?p[i]:p[i]/100;
gl.bindBuffer(gl.ARRAY_BUFFER,pb);gl.bufferSubData(gl.ARRAY_BUFFER,n*16,data.subarray(n*4,(n+k)*4));n+=k}
