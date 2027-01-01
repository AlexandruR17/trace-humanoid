// Grafice cu linii, în SVG: o singură axă verticală, valori la trecerea cu mouse-ul
const NS='http://www.w3.org/2000/svg',fmt=(x,d=1)=>x==null||!isFinite(x)?'–':(Math.abs(x)<.5*10**-d?0:Number(x)).toLocaleString('ro-RO',{minimumFractionDigits:d,maximumFractionDigits:d});
function nice(v){const p=10**Math.floor(Math.log10(v||1)),q=v/p;return(q<=1?1:q<=2?2:q<=2.5?2.5:q<=5?5:10)*p}
class Chart{
 constructor(host,o){this.o={h:190,d:1,unit:'',xunit:'s',...o};this.el=document.createElement('div');this.el.className='chart';host.append(this.el);
  this.key=document.createElement('div');this.key.className='key';this.svg=document.createElementNS(NS,'svg');this.svg.setAttribute('role','img');this.svg.setAttribute('aria-label',o.label);this.tip=document.createElement('div');this.tip.className='tip';this.tip.hidden=true;this.el.append(this.key,this.svg,this.tip);
  this.svg.onpointermove=e=>{this.at=e.offsetX;this.hover()};this.svg.onpointerleave=()=>{this.at=null;this.hover()}}
 // xs: valorile pe orizontală; ys: câte un șir pe serie
 set(xs,ys){const o=this.o,W=this.el.clientWidth;if(!W)return;const H=o.h,L=46,R=12,T=8,B=24;this.xs=xs;this.ys=ys;
  const flat=ys.flat().filter(v=>v!=null);let lo=o.min??Math.min(0,...flat),hi=o.max??Math.max(...flat,o.floor??0);for(const m of o.marks||[])if(m.v<hi*1.6)hi=Math.max(hi,m.v*1.05);if(!(hi>lo))hi=lo+1;
  const st=nice((hi-lo)/4);hi=Math.ceil(hi/st-1e-9)*st;if(o.min==null)lo=Math.floor(lo/st+1e-9)*st;
  const x0=xs[0]??0,x1=Math.max(xs.at(-1)??1,x0+(o.span||1e-6));const X=this.X=v=>L+(v-x0)/(x1-x0)*(W-L-R),Y=this.Y=v=>T+(hi-v)/(hi-lo)*(H-T-B);
  let dec=0;while(dec<3&&Math.abs(st*10**dec-Math.round(st*10**dec))>1e-6)dec++;let s='';
  for(let v=lo;v<=hi+st/2;v+=st)s+=`<line x1="${L}" x2="${W-R}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--line)"/><text x="${L-7}" y="${Y(v)+4}" text-anchor="end">${fmt(v,dec)}</text>`;
  const sx=nice((x1-x0)/6);for(let v=Math.ceil(x0/sx)*sx;v<=x1;v+=sx)s+=`<text x="${X(v)}" y="${H-5}" text-anchor="middle">${o.clock?clock(v):fmt(v,sx<1?1:0)}</text>`;
  for(const m of o.marks||[])if(m.v<=hi)s+=`<line x1="${L}" x2="${W-R}" y1="${Y(m.v)}" y2="${Y(m.v)}" stroke="var(--muted)" stroke-dasharray="5 4"/><text x="${W-R}" y="${Y(m.v)-5}" text-anchor="end">${m.name}</text>`;
  for(const m of o.at||[])if(m.x!=null)s+=`<line x1="${X(m.x)}" x2="${X(m.x)}" y1="${T}" y2="${H-B}" stroke="var(--muted)" stroke-dasharray="5 4"/><text x="${X(m.x)+5}" y="${T+12}">${m.name}</text>`;
  ys.forEach((y,i)=>{let d='',pen=false;y.forEach((v,k)=>{if(v==null){pen=false;return}d+=(pen?'L':'M')+X(xs[k]).toFixed(1)+' '+Y(Math.min(v,hi)).toFixed(1);pen=true});s+=`<path d="${d}" fill="none" stroke="var(--s${i+1})" stroke-width="2" stroke-linejoin="round"/>`});
  this.svg.setAttribute('viewBox',`0 0 ${W} ${H}`);this.svg.setAttribute('height',H);this.svg.innerHTML=s+'<line id="h" stroke="var(--ink)" opacity=".5" visibility="hidden"/>';
  if(ys.length>1)this.key.innerHTML=o.series.map((q,i)=>`<span><i style="background:var(--s${i+1})"></i>${q}: <b>${fmt(ys[i].at(-1),o.d)}${o.unit&&' '+o.unit}</b></span>`).join('');this.hover()}
 hover(){const l=this.svg.querySelector('#h');if(!l||this.at==null||!this.xs?.length){this.tip.hidden=true;l?.setAttribute('visibility','hidden');return}
  let k=0;this.xs.forEach((v,i)=>{if(Math.abs(this.X(v)-this.at)<Math.abs(this.X(this.xs[k])-this.at))k=i});const x=this.X(this.xs[k]),o=this.o;
  for(const[a,v]of[['x1',x],['x2',x],['y1',8],['y2',o.h-24]])l.setAttribute(a,v);l.setAttribute('visibility','visible');
  this.tip.hidden=false;this.tip.innerHTML=`${o.clock?clock(this.xs[k]):fmt(this.xs[k],o.xd??1)+' '+o.xunit}<br>`+this.ys.map((y,i)=>`${o.series.length>1?o.series[i]+': ':''}<b>${fmt(y[k],o.d)} ${o.unit}</b>`).join('<br>');
  this.tip.style.left=Math.min(Math.max(x,70),this.el.clientWidth-70)+'px';this.tip.style.top=this.key.offsetHeight+10+'px'}}
