// Paginile, comenzile și legătura cu misiunea
const C=['var(--good)','var(--warn)','var(--bad)'],LEVEL=['good','warn','bad'];
const clock=t=>`${t/60|0}:${String(Math.floor(t%60)).padStart(2,'0')}`,esc=x=>String(x??'–').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'})[c]);
const put=(id,html)=>{const e=$(id);if(e&&e._h!==html){e._h=html;e.innerHTML=html}},chip=(k,t)=>`<span class="chip ${k}"><i></i>${esc(t)}</span>`;
const facts=o=>'<dl class="facts">'+Object.entries(o).map(([k,v])=>`<dt>${k}</dt><dd>${v}</dd>`).join('')+'</dl>',table=(h,rows)=>`<table><thead><tr>${h.map(x=>`<th class="${x[0]==='>'?'r':''}">${x.replace('>','')}</th>`).join('')}</tr></thead><tbody>${rows.map(r=>`<tr>${r.map((c,i)=>`<td class="${h[i][0]==='>'?'r':''}">${c}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
let nlog=0,fail=0,H=[],COL=[],FOTO=[],hasReport=false,page='',far=-99,last=0;
const col=(k,from=0)=>{const i=COL.indexOf(k);return H.slice(from).map(r=>r[i])},charts={};
// istoricul unui grafic: ultimele `sec` secunde sau toată misiunea
function plot(id,keys,o){const host=$(id);if(!host||!H.length)return;const c=charts[id]?.host===host?charts[id].c:(charts[id]={host,c:new Chart(host,o)}).c;let a=0;if(o.last){const t=H.at(-1)[0]-o.last;a=Math.max(0,H.findIndex(r=>r[0]>=t))}
const step=Math.max(1,Math.ceil((H.length-a)/600)),pick=v=>v.filter((_,i)=>i%step===0||i===v.length-1);c.set(pick(col('t',a)),keys.map(k=>pick(col(k,a))))}
function raw(id,xs,ys,o){const host=$(id);if(!host)return;const c=charts[id]?.host===host?charts[id].c:(charts[id]={host,c:new Chart(host,o)}).c;Object.assign(c.o,o);c.set(xs,ys)}

// --- evenimentele din jurnal, pe tipuri
let LOG=[],filter='toate';const say=x=>x.replace(/(\d)\.(\d)/g,'$1,$2');
const KINDS={alerta:['bad','Alertă',/^pericol|replică seismică|undă slabă|prioritate roșu|stop/i],atentie:['warn','Atenție',/^atenție|alunecă|motor cald|praf dens|prioritate galben|acoperiș lăsat|nu răspunde/i],victima:['vic','Victimă',/victim|respirație|bătăi/i],info:['','Informare',/./]};
const kind=m=>Object.keys(KINDS).find(k=>KINDS[k][2].test(m));
// --- bara de sus și pagina Misiune
const PLACES=[['Curte',-1e9],['Prima placă căzută',-10],['Placa cea mai joasă',-4.5],['Camera 1',-.5],['Camera 2',7.7]];
function bar(){$('nr').textContent=S.numar||'–';$('begun').textContent=S.inceput||'–';$('mode').textContent=$('mode').title=S.rezultat?'Misiune îndeplinită':S.mod||'Pornire';$('zone').textContent=S.zona||'Aștept datele misiunii';const B=S.bord,hot=B&&Math.max(...B.motoare.map(m=>m.t));
const v=[['Timp',S.t!=null?clock(S.t):'–']];if(B)v.push(['Baterie',fmt(B.baterie.procent,0)+' %'],['Viteză',fmt(H.at(-1)?.[COL.indexOf('viteza')],1)+' m/s'],['Motorul cel mai cald',fmt(hot,0)+' °C'],['Abatere localizare',fmt(B.loc.erori.fuziune*100,0)+' cm']);
put('vitals',v.map(([a,b])=>`<div><dt>${a}</dt><dd>${b}</dd></div>`).join(''))}
function steps(){if(S.robot)far=Math.max(far,S.robot[0]);let k=0;PLACES.forEach((p,i)=>{if(far>=p[1])k=i});if((S.salvatori||[]).length||S.stare==='GASIT')k=5;if(S.rezultat)k=6;
put('steps',[...PLACES.map(p=>p[0]),'Preluarea victimelor'].map((x,i)=>`<li class="${i<k?'done':i===k?'here':''}"${i===k?' aria-current="step"':''}>${x}<small>${i<k?'încheiat':i===k?'acum':'urmează'}</small></li>`).join(''))}
const PRIO={'roșu':'bad','galben':'warn','verde':'good'},prio=v=>v.preluat?chip('good','Preluată'):v.prioritate?chip(PRIO[v.prioritate]||'',`Prioritate ${v.prioritate}`):chip('off','Se evaluează');
function hazards(host){if(!host)return;(S.pericole||[]).forEach((q,i)=>{let b=host.children[i];if(!b){b=document.createElement('div');b.className='meter';b.innerHTML='<div><span></span><span></span></div><div class="track"><i></i><b style="left:50%" title="prag de atenție"></b><b style="left:85%" title="prag de pericol"></b></div>';host.append(b)}
const s=b.querySelectorAll('span');s[0].textContent=q.nume;s[1].innerHTML=chip(LEVEL[q.nivel],q.text+['',', atenție',', pericol'][q.nivel]);const t=b.querySelector('.track i');t.style.width=q.plin*100+'%';t.style.background=C[q.nivel]})}
const RANK=['În limite','Atenție','Pericol'];
function kpi(){const V=S.victime||[],q=(S.pericole||[]).reduce((a,b)=>b.nivel>(a?.nivel??-1)?b:a,null),red=V.filter(v=>v.prioritate==='roșu').length;
put('kpi',[['Victime identificate',V.length,red?chip('bad',red===1?'una cu prioritate roșu':red+' cu prioritate roșu'):V.length?'niciuna cu prioritate roșu':'căutarea e în curs'],['Victime preluate',`${V.filter(v=>v.preluat).length}<small> din ${V.length}</small>`,S.rezultat?chip('good','misiune îndeplinită'):'de echipa de salvare'],
['Atmosfera lângă robot',q?RANK[q.nivel]:'–',q?q.nivel?chip(LEVEL[q.nivel],`${q.nume}: ${q.text}`):'gaz, CO și radiații sub praguri':'–'],['Riscul clădirii',S.risc?esc(S.risc[0].toUpperCase()+S.risc.slice(1)):'În evaluare',S.risc?'pentru echipa de salvare':'se stabilește la finalul căutării']].map(([a,b,c])=>`<div><span>${a}</span><b>${b}</b><small>${c}</small></div>`).join(''))}
function pMisiune(){kpi();steps();hazards(document.querySelector('.bars'));put('mini',(S.victime||[]).map(v=>`<div class="person"><span>Victima ${esc(v.nr)}</span>${prio(v)}</div>`).join('')||'<span class="muted">Încă nicio victimă găsită.</span>')}

// --- Starea robotului
const ROBOT=`<h1>Starea robotului</h1><p class="muted" id="rsum"></p><div class="panels"><section class="panel w12"><h2>Starea sistemelor</h2><div id="sys"></div></section>
<section class="panel w4"><h2>Baterie</h2><div id="bat"></div></section>
<section class="panel w8"><h2>Puterea consumată</h2><div id="cpower"></div></section>
<section class="panel w5"><h2>Motoare: temperatura bobinajului</h2><div id="body"></div></section>
<section class="panel w7"><h2>Cele mai calde motoare</h2><div id="hot"></div><details><summary>Toate motoarele</summary><div id="all"></div></details></section>
<section class="panel w5"><h2>Tălpile</h2><div id="soles"></div></section>
<section class="panel w3"><h2>Înclinarea corpului</h2><div id="tilt"></div></section>
<section class="panel w4"><h2>Localizare fără GPS</h2><div id="loc"></div></section>
<section class="panel w12"><h2>Cât greșește poziția calculată de robot</h2><div id="cloc"></div></section></div>`;
const JOINTS=[['Umăr','shoulder',58,84],['Cot','elbow',74,134],['Șold','hip',30,178],['Genunchi','knee',34,238],['Gleznă','ankle',36,296]];
const heat=t=>`color-mix(in oklab,var(--s2) ${Math.round(Math.min(Math.max((t-25)/65,0),1)*100)}%,var(--track))`;
function figure(M){let s='<svg viewBox="0 0 300 330" role="img" aria-label="Schema robotului văzut din față, cu temperatura fiecărei articulații" style="max-height:340px;width:100%"><g fill="none" stroke="var(--line)" stroke-width="17" stroke-linecap="round" stroke-linejoin="round"><path d="M150 82V160M92 84H208M92 84L76 134V176M208 84L224 134V176M120 178H180M120 178L116 238 114 300M180 178L184 238 186 300"/></g><rect x="131" y="24" width="38" height="42" rx="13" fill="var(--line)"/>';
const node=(x,y,ms,name)=>{const m=ms.reduce((a,b)=>b.t>a.t?b:a);return`<g><title>${esc(name)}: ${ms.map(q=>esc(q.nume)+' '+fmt(q.t,0)+' °C').join('; ')}</title><circle cx="${x}" cy="${y}" r="16" fill="${heat(m.t)}" stroke="var(--surface)" stroke-width="2"/><text x="${x}" y="${y+4.5}" text-anchor="middle" style="font-size:13px;font-weight:600;fill:${m.t>62?'#14202b':'var(--ink)'}">${fmt(m.t,0)}</text></g>`};
for(const[n,k,dx,y]of JOINTS)for(const[side,sx,w]of[['right_',-1,'dreapta'],['left_',1,'stânga']]){const ms=M.filter(m=>m.cheie.startsWith(side+k));if(ms.length)s+=node(150+sx*dx,y,ms,n+' '+w)}
const t=M.filter(m=>/torso|waist/.test(m.cheie));if(t.length)s+=node(150,122,t,'Trunchi');return s+'<text x="40" y="20" style="fill:var(--muted);font-size:13px">dreapta</text><text x="222" y="20" style="fill:var(--muted);font-size:13px">stânga</text></svg><small>Temperatura cea mai mare din fiecare articulație, în °C. De la 90 °C robotul își reduce efortul.</small>'}
function soles(T,g){let s='<svg viewBox="0 0 320 215" role="img" aria-label="Forța pe cele patru celule ale fiecărei tălpi" style="width:100%;max-height:250px">';T.forEach((f,i)=>{const X=22+i*156,w=120,h=170;s+=`<rect x="${X}" y="6" width="${w}" height="${h}" rx="34" fill="var(--raise)" stroke="${f.aluneca?'var(--bad)':'var(--line)'}" stroke-width="${f.aluneca?3:1.5}"/>`;
[[0,1],[1,1],[0,0],[1,0]].forEach(([cx,cy],k)=>{const x=X+33+cx*54,y=42+cy*96,v=f.celule[k];s+=`<circle cx="${x}" cy="${y}" r="${6+Math.sqrt(Math.max(v,0))*1.15}" fill="var(--s1)" opacity=".85"/><text x="${x}" y="${y+33}" text-anchor="middle" style="font-size:12px;fill:var(--ink)">${fmt(v,0)} N</text>`});
if(f.cop){const x=X+w/2-f.cop[1]/g.y*27,y=138-(f.cop[0]-g.x0)/(g.x1-g.x0)*96;s+=`<path d="M${x-8} ${y}h16M${x} ${y-8}v16" stroke="var(--s2)" stroke-width="4"/>`}
s+=`<text x="${X+w/2}" y="205" text-anchor="middle" style="font-size:13px;fill:var(--ink)">${i?'Dreapta':'Stânga'}: ${fmt(f.total,0)} N</text>`});return s+'</svg>'}
function horizon(a){const p=Math.max(-90,Math.min(90,a.tangaj));return`<svg viewBox="0 0 200 200" role="img" aria-label="Orizont artificial" style="width:100%;max-height:200px"><defs><clipPath id="k"><circle cx="100" cy="100" r="88"/></clipPath></defs><g clip-path="url(#k)"><rect width="200" height="200" fill="#7fb4e8"/><g transform="rotate(${-a.ruliu} 100 100)"><rect x="-100" y="${100+p*1.1}" width="400" height="400" fill="#8a6a4d"/><path d="M-100 ${100+p*1.1}H300" stroke="#fff" stroke-width="2"/>${[-60,-30,30,60].map(q=>`<path d="M80 ${100+(p+q)*1.1}h40" stroke="#fff" stroke-width="1.5"/>`).join('')}</g></g><path d="M48 100h34M118 100h34M100 96v8" stroke="#14202b" stroke-width="4"/><circle cx="100" cy="100" r="88" fill="none" stroke="var(--line)" stroke-width="3"/></svg>`}
function pRobot(slow){const B=S.bord;if(!B){put('rsum','Aștept datele de la bord. Dacă misiunea rulează cu --fara_bord, ele lipsesc.');return}
const b=B.baterie,M=[...B.motoare].sort((x,y)=>y.t-x.t),slip=B.talpi.some(f=>f.aluneca);
const er=B.loc.erori.fuziune,lean=Math.max(Math.abs(B.atitudine.ruliu),Math.abs(B.atitudine.tangaj)),low=S.stare==='PATRU_LABE'||S.stare==='RIDICARE',vis=B.distanta.vizibil,g=(a,b)=>a?0:b?1:2;
const sys=[['Alimentare',g(b.procent>30,b.procent>15),fmt(b.procent,0)+' %','minimum 15 %'],['Motoare',g(M[0].t<70,M[0].t<90),fmt(M[0].t,0)+' °C','maximum 90 °C'],['Aderența tălpilor',slip?1:0,slip?'talpa alunecă':`${B.alunecari} ${B.alunecari===1?'alunecare':'alunecări'} până acum`,'fără alunecare'],['Echilibru',low?0:g(lean<20,lean<40),low?'mers în patru labe':fmt(lean,0)+'° înclinare','maximum 20° în picioare'],['Localizare',g(er<.5,er<1),fmt(er*100,0)+' cm abatere','maximum 50 cm'],['Vizibilitate prin praf',g(vis>75,vis>=25),fmt(vis,0)+' % din imagine','minimum 25 %']];
const worst=Math.max(...sys.map(q=>q[1]));put('rsum',`${chip(LEVEL[worst],['Toate sistemele funcționează normal','Un sistem cere atenție','Un sistem este în afara limitelor'][worst])} &nbsp; Viteza permisă: ${fmt(B.viteza*100,0)} %`);
if(slow)put('sys',table(['Sistem','Stare','Valoare','Limită'],sys.map(q=>[q[0],chip(LEVEL[q[1]],['Normal','Atenție','În afara limitei'][q[1]]),q[2],q[3]])));
put('soles',soles(B.talpi,B.talpa)+`<small>Crucea arată centrul de presiune. Alunecări până acum: ${B.alunecari}.</small>`);put('tilt',horizon(B.atitudine)+facts({Ruliu:fmt(B.atitudine.ruliu,0)+'°',Tangaj:fmt(B.atitudine.tangaj,0)+'°','Accelerație':fmt(B.atitudine.acc/9.81,2)+' g'}));
if(!slow)return;
put('bat',`<div class="num">${fmt(b.procent,0)}<small>%</small></div><div class="track" style="margin-top:10px"><i style="width:${b.procent}%;background:${C[b.procent>30?0:b.procent>15?1:2]}"></i></div>`+facts({'Autonomie la ritmul de acum':fmt(b.minute,0)+' min',Tensiune:fmt(b.tensiune,1)+' V',Curent:fmt(b.curent,1)+' A',Consumat:fmt(b.consum,1)+' Wh'}));
put('body',figure(M));const rows=a=>a.map(m=>[esc(m.nume),fmt(m.t,1)+' °C',fmt(Math.abs(m.cuplu),0)+' N·m',fmt(Math.abs(m.curent),1)+' A',`${fmt(m.plin*100,0)} %`]),head=['Motor','>Temperatură','>Cuplu','>Curent','>Din cuplul maxim'];
put('hot',table(head,rows(M.slice(0,6))));put('all',table(head,rows(M)));
const e=B.loc.erori;put('loc',`<div class="num">${fmt(e.fuziune*100,0)}<small>cm abatere</small></div>`+facts({'Drum parcurs':fmt(B.loc.drum,0)+' m','Cât de sigur se crede filtrul':'± '+fmt(B.loc.sigma*100,0)+' cm','Doar encodere':fmt(e.encodere,2)+' m','Doar IMU':fmt(e.imu,1)+' m'})+'<p class="muted" style="margin:10px 0 0">Filtrul Kalman unește IMU-ul cu encoderele. Poziția reală se știe doar în simulare.</p>');
plot('cpower',['putere'],{label:'Puterea electrică în timp',series:['Putere'],unit:'W',d:0,clock:1,h:200});
plot('cloc',['er_fuziune','er_encodere'],{label:'Abaterea poziției în timp',series:['Filtru Kalman','Doar encodere'],unit:'m',d:2,clock:1,h:200})}

// --- Legătura radio
const VIA={direct:'direct',drona:'prin dronă'};
const linkChip=()=>{const r=S.radio;return r?chip(LEVEL[r.nivel],`${['Activă','Slabă','Foarte slabă'][r.nivel]}, ${VIA[r.prin]}`):chip('good','Activă')};
// --- Senzori
let chosen='gaz',pick=0;
const on=['good','Activ'],SENS=[
['gaz','Gaz metan (MQ-4)','piept',B=>[...(S.pericole?[[LEVEL[S.pericole[0].nivel],['Activ','Atenție','Pericol'][S.pericole[0].nivel]]]:[['off','Așteaptă']]),S.pericole?.[0].text]],
['co','Monoxid de carbon','piept',B=>[[LEVEL[S.pericole?.[1].nivel??0],['Activ','Atenție','Pericol'][S.pericole?.[1].nivel??0]],S.pericole?.[1].text]],
['rad','Radiații','piept',B=>[[LEVEL[S.pericole?.[2].nivel??0],['Activ','Atenție','Pericol'][S.pericole?.[2].nivel??0]],S.pericole?.[2].text]],
['dist','Ultrasunete','piept',B=>B.distanta.ultrasunete==null?[['off','Fără ecou'],'peste 4 m']:[on,fmt(B.distanta.ultrasunete,2)+' m']],
['dist','Camera de adâncime','cap',B=>B.distanta.vizibil<25?[['bad','Acoperită de praf'],fmt(B.distanta.vizibil,0)+' % vizibil']:B.distanta.vizibil<75?[['warn','Praf'],fmt(B.distanta.vizibil,0)+' % vizibil']:[on,B.distanta.camera==null?'peste 8 m':fmt(B.distanta.camera,2)+' m']],
['img','Camera termică','cap',B=>[on,'96 × 64 pixeli']],
['img','Camera video','cap',B=>S.pov?[on,'imagine color']:[['off','Oprită'],'']],
['talpi','Forță în tălpi','8 celule',B=>B.talpi.some(f=>f.aluneca)?[['warn','Alunecă'],'']:[on,fmt(B.talpi[0].total+B.talpi[1].total,0)+' N']],
['imu','IMU','trunchi',B=>[on,fmt(B.atitudine.ruliu,0)+'° / '+fmt(B.atitudine.tangaj,0)+'°']],
['imu','Encodere','23 de articulații',B=>[on,fmt(H.at(-1)?.[COL.indexOf('viteza')],2)+' m/s']],
['motor','Curent și temperatură motoare','23 de motoare',B=>{const t=Math.max(...B.motoare.map(m=>m.t));return[t<70?on:['warn','Cald'],fmt(t,0)+' °C']}],
['radio','Legătura radio','868 MHz',B=>S.radio?[[LEVEL[S.radio.nivel],['Activă','Slabă','Foarte slabă'][S.radio.nivel]],fmt(S.radio.dbm,0)+' dBm']:[['off','Fără date'],'']],
['placa','Accelerometru pe placă','în pachetul lăsat',B=>!B.placa?[['off','Încă nelăsat'],'']:B.placa.raport>10?[['bad','Alarmă'],'']:[on,'200 Hz']]];
const INFO={gaz:['Gaz metan: de la aer la procente','Senzorul MQ-4 își schimbă rezistența când apare metan. Circuitul o transformă în tensiune, apoi în cod numeric, iar calibrarea în procente din limita de explozie (LIE).','<div class="chain" id="chain"></div><h3>Cu și fără calibrare</h3><div id="g1"></div>'],
co:['Monoxid de carbon','Peste 20 ppm robotul anunță atenție, peste 100 ppm pericol.','<div id="g1"></div>'],rad:['Radiații','Peste 1 µSv/h robotul anunță atenție, peste 100 µSv/h pericol.','<div id="g1"></div>'],
dist:['Distanța din față, și prin praf','Camera e precisă, dar nu vede prin praf. Ultrasunetele trec prin el. Robotul le combină după cât de sigură e fiecare măsurătoare.','<div id="dfacts"></div><h3>Distanța, ultimele 40 s</h3><div id="g1"></div><h3>Cât vede camera</h3><div id="g2"></div>'],
img:['Camerele de pe cap','Camera termică găsește sursele calde, iar cea de adâncime construiește harta. Imaginile live sunt pe pagina Imagini.','<a class="button" href="#imagini">Deschide pagina Imagini</a>'],
talpi:['Forța din tălpi','Patru celule pe talpă dau forța și centrul de presiune. Dacă o talpă încărcată se mișcă, robotul alunecă și încetinește.','<div id="g1"></div><h3>Cât din aderență folosește</h3><p class="muted">Forța orizontală împărțită la cea verticală. Când trece de coeficientul de frecare, talpa alunecă.</p><div id="g2"></div>'],
imu:['IMU și encodere, împreună','IMU-ul prezice mișcarea, iar encoderele o corectează la fiecare pas. Filtrul Kalman află singur și deriva giroscopului.','<div id="g1"></div><h3>Înclinarea corpului</h3><div id="g2"></div>'],
motor:['Motoarele','Din curent se calculează căldura și temperatura bobinajului. Peste 70 °C robotul anunță, peste 90 °C reduce efortul.','<div id="g1"></div><p style="margin-top:12px"><a class="button" href="#robot">Vezi toate motoarele</a></p>'],
radio:['Legătura radio prin beton','Fiecare placă dintre robot și centru slăbește semnalul. Când drona stă deasupra blocului, robotul poate transmite prin ea.','<div id="rfacts"></div><h3>Puterea semnalului</h3><div id="g1"></div>'],
placa:['Accelerometrul lăsat pe placă','Rămâne în pachetul de lângă victimă. Simte unda slabă de dinaintea zguduiturii și măsoară frecvența proprie a clădirii: dacă scade după replică, structura a slăbit.','<div id="pfacts"></div><h3>Vibrația plăcii, ultimele 3 s</h3><div id="g1"></div><h3>Raportul care declanșează alarma (graficul se oprește la 30)</h3><div id="g2"></div><h3>Spectrul vibrației</h3><div id="g3"></div>']};
const SENSORS='<h1>Senzori</h1><p class="muted" id="ssum"></p><div id="sens"><div id="list"></div><section class="panel" id="detail"></section></div>';
function openSensor(k,i=SENS.findIndex(q=>q[0]===k)){chosen=k;pick=i;const[a,b,c]=INFO[k];$('detail').innerHTML=`<h2>${a}</h2><p class="muted">${b}</p>${c}`;pSenzori(true)}
function pSenzori(slow){const B=S.bord;if(!B){put('ssum','Aștept datele de la bord.');return}if(!slow)return;
if(!$('list').children.length){SENS.forEach((q,i)=>{const b=document.createElement('button');b.innerHTML=`<span>${q[1]}</span><span class="v"></span><small>${q[2]}</small><span></span>`;b.onclick=()=>openSensor(q[0],i);$('list').append(b)});$('detail').innerHTML||openSensor(chosen)}
let act=0;SENS.forEach((q,i)=>{const b=$('list').children[i],[st,v]=q[3](B);act+=st[0]!=='off';b.children[1].textContent=v||'';const h=chip(...st);if(b._h!==h)b.children[3].innerHTML=b._h=h;b.setAttribute('aria-pressed',i===pick)});put('ssum',`${act} din ${SENS.length} active. Alege un senzor ca să vezi ce măsoară.`);
const g=B.gaz,d=B.distanta,p=B.placa;
if(chosen==='gaz'){put('chain',[['Aer',fmt(g.ppm,0)+' ppm','metan'],['Senzor',fmt(g.rs/1000,1)+' kΩ','rezistență'],['Divizor',fmt(g.v,2)+' V','din 5 V'],['Filtru RC',fmt(g.adc,2)+' V','adus la 3,3 V'],['Convertor',g.cod,'din 4095'],['Calibrat',fmt(g.lie,1)+' %','LIE']].map(x=>`<div><small>${x[0]}</small><b>${x[1]}</b><small>${x[2]}</small></div>`).join(''));
plot('g1',['gaz','gaz_necalibrat'],{label:'Concentrația de metan',series:['Calibrat','Necalibrat'],unit:'% LIE',clock:1,marks:[{v:10,name:'atenție'},{v:20,name:'pericol'}]})}
if(chosen==='co')plot('g1',['co'],{label:'Monoxid de carbon',series:['CO'],unit:'ppm',d:0,clock:1,h:260,marks:[{v:20,name:'atenție'},{v:100,name:'pericol'}]});
if(chosen==='rad')plot('g1',['radiatii'],{label:'Radiații',series:['Doză'],unit:'µSv/h',d:2,clock:1,h:260,marks:[{v:1,name:'atenție'},{v:100,name:'pericol'}]});
if(chosen==='dist'){put('dfacts',facts({'Timpul ecoului':d.ecou==null?'fără ecou':d.ecou.toLocaleString('ro-RO')+' µs','Distanța combinată':d.fuziune==null?'liber':fmt(d.fuziune,2)+' m','Ponderea camerei':fmt(d.pondere,0)+' %','Ponderea ultrasunetelor':d.ultrasunete==null?'0 %':fmt(100-d.pondere,0)+' %'}));
plot('g1',['ultrasunete','camera','fuziune'],{label:'Distanța până la obstacol',series:['Ultrasunete','Cameră','Combinat'],unit:'m',d:2,clock:1,last:40});plot('g2',['vizibil'],{label:'Pixeli valizi',series:['Vizibil'],unit:'%',d:0,clock:1,h:130,min:0,max:100})}
if(chosen==='talpi'){plot('g1',['talpa_st','talpa_dr'],{label:'Forța pe fiecare talpă',series:['Stânga','Dreapta'],unit:'N',d:0,clock:1,last:10});plot('g2',['frecare'],{label:'Aderența folosită',series:['Aderență'],d:2,clock:1,h:150})}
if(chosen==='imu'){plot('g1',['er_fuziune','er_encodere'],{label:'Abaterea poziției',series:['Filtru Kalman','Doar encodere'],unit:'m',d:2,clock:1});plot('g2',['ruliu','tangaj'],{label:'Înclinarea corpului',series:['Ruliu','Tangaj'],unit:'°',d:0,clock:1})}
if(chosen==='radio'&&S.radio){const r=S.radio;put('rfacts',facts({'Drumul folosit':r.prin==='drona'?'robot, dronă, centru':'robot, centru','Semnal direct':fmt(r.direct,0)+' dBm','Semnal prin dronă':r.releu==null?'drona nu e pe poziție':fmt(r.releu,0)+' dBm','Pachete pierdute':fmt(r.pierdute,0)+' %','Ultima imagine':fmt(r.vechime,1)+' s în urmă'}));
plot('g1',['semnal'],{label:'Puterea semnalului',series:['Semnal'],unit:'dBm',d:0,clock:1,h:240,min:-120,max:0,marks:[{v:-78,name:'slab'},{v:-88,name:'jumătate pierdut'}]})}
if(chosen==='motor')plot('g1',['motor'],{label:'Temperatura celui mai cald motor',series:['Temperatură'],unit:'°C',d:0,clock:1,h:260,marks:[{v:70,name:'anunță'},{v:90,name:'reduce efortul'}]});
if(chosen==='placa'){if(!p){put('pfacts','<p class="none">Robotul îl lasă lângă prima victimă. Graficele apar după aceea.</p>');return}
put('pfacts',facts({'Frecvența proprie acum':p.dupa||p.inainte?fmt(p.dupa||p.inainte,2)+' Hz':'se măsoară','Înainte de replică':p.dupa?fmt(p.inainte,2)+' Hz':'–','Rigiditate pierdută':p.dupa?fmt((1-(p.dupa/p.inainte)**2)*100,0)+' %':'–','Avertizare înainte de zguduitură':p.avans?fmt(p.avans,1)+' s':'–'}));
raw('g1',p.unda.map((_,i)=>(i-p.unda.length)/200),[p.unda],{label:'Accelerația plăcii',series:['Accelerație'],unit:'mg',d:1,xd:2,h:170});
plot('g2',['raport'],{label:'Energia de acum față de media lungă',series:['Raport'],d:1,clock:1,h:150,last:60,min:0,max:30,marks:[{v:10,name:'alarmă'}]});
if(p.f.length)raw('g3',p.f,[p.a],{label:'Spectrul vibrației',series:['Amplitudine'],d:2,xunit:'Hz',h:170,min:0,max:1,at:[{x:p.dupa||p.inainte,name:'frecvența proprie'}]})}}

// --- Jurnalul operațiunii
const JOURNAL=`<div class="head"><div><h1>Jurnalul operațiunii</h1><p class="muted" id="jsum"></p></div><div class="act"><button id="csv">Descarcă jurnalul (CSV)</button></div></div><div class="tabs" id="tabs" role="group" aria-label="Filtru pe tip"></div><section class="panel"><div id="jt"></div></section>`;
function pJurnal(){const c={};LOG.forEach(e=>c[e.k]=(c[e.k]||0)+1);put('jsum',LOG.length?`${LOG.length} evenimente înregistrate. Ora este cea din misiune.`:'Niciun eveniment încă.');
put('tabs',[['toate','Toate',LOG.length],...Object.entries(KINDS).map(([k,v])=>[k,v[1],c[k]||0])].map(([k,t,m])=>`<button data-k="${k}" aria-pressed="${k===filter}">${t} <small>${m}</small></button>`).join(''));
const rows=LOG.filter(e=>filter==='toate'||e.k===filter).reverse();put('jt',rows.length?table(['Nr.','Ora','Tip','Eveniment'],rows.map(e=>[e.i,clock(e.t),chip(KINDS[e.k][0]||'off',KINDS[e.k][1]),esc(say(e.m))])):'<p class="none">Niciun eveniment de acest tip.</p>')}
// --- Imagini
const IRON=[[0,0,10],[70,0,120],[190,30,100],[245,120,20],[255,215,50],[255,255,245]];
const PICS=`<h1>Imagini</h1><p class="muted" id="isum">Aștept imaginile de la robot.</p><div class="panels"><section class="panel w6 pic"><h2>Camera termică</h2><canvas id="cterm" width="96" height="64"></canvas><div class="scale"><span id="t0"></span><i style="background:linear-gradient(90deg,${IRON.map(c=>`rgb(${c})`)})"></i><span id="t1"></span></div></section>
<section class="panel w6 pic"><h2>Camera de adâncime</h2><canvas id="cdep" width="96" height="64"></canvas><div class="scale"><span>departe</span><i style="background:linear-gradient(90deg,#14283d,#338ced,#eaf4ff)"></i><span>aproape</span></div></section>
<section class="panel w12"><h2>Fotografii făcute de robot</h2><div class="photos" id="photos"></div></section></div>`;
const ramp=(A,v)=>{const q=v/255*(A.length-1),i=Math.min(q|0,A.length-2),f=q-i;return A[i].map((a,k)=>a+(A[i+1][k]-a)*f)};
function paint(id,b64,w,h,A,zero){const c=$(id);if(c.width!==w||c.height!==h){c.width=w;c.height=h}const s=atob(b64),x=c.getContext('2d'),im=x.createImageData(w,h);for(let i=0;i<w*h;i++){const v=s.charCodeAt(i),r=zero&&!v?[8,11,15]:ramp(A,v);im.data.set([r[0],r[1],r[2],255],i*4)}x.putImageData(im,0,0)}
async function frames(){if(page==='imagini')try{const f=await(await fetch('/cadre')).json();if(f.w){paint('cterm',f.termic,f.w,f.h,IRON);paint('cdep',f.adancime,f.w,f.h,[[20,40,61],[51,140,237],[234,244,255]],true);$('t0').textContent=fmt(f.rece,0)+' °C';$('t1').textContent=fmt(f.cald,0)+' °C';put('isum',S.radio&&S.radio.vechime>1.5?`Semnal slab: imaginea e de acum ${fmt(S.radio.vechime,0)} s. Robotul continuă singur.`:'Ce vede robotul acum. În praf, camera de adâncime pierde pixeli (negru).')}}catch(e){}setTimeout(frames,500)}
let shown=0;function pImagini(){if(FOTO.length===shown&&shown)return;if(!FOTO.length){put('photos','<p class="none">Robotul face câte o poză la intrarea în fiecare zonă și la fiecare victimă.</p>');return}if(!shown)$('photos').replaceChildren();
for(;shown<FOTO.length;shown++){const k=shown,f=document.createElement('figure'),i=new Image(),c=document.createElement('figcaption');let tries=0;i.alt=FOTO[k].text;i.onerror=()=>{if(tries++<20)setTimeout(()=>i.src=`/foto/${k}?${tries}`,1000)};i.src='/foto/'+k;c.textContent=`${clock(FOTO[k].t)} – ${FOTO[k].text}`;f.append(i,c);$('photos').append(f)}}

// --- Victime și raport
const REPORT=`<div class="head"><div><h1>Victime și raport</h1><p class="muted" id="vsum"></p></div><div id="open"></div></div><div class="panels">
<section class="panel w12"><h2>Victime</h2><div id="vt"></div></section><section class="panel w7"><h2>Riscul clădirii, pe zone</h2><div id="risk"></div></section><section class="panel w5 short"><h2>Pericole acum</h2><div class="bars" id="hz2"></div></section>
<section class="panel w12"><h2>Oameni expuși: fără robot și cu TRACE</h2><div id="cmp"></div></section></div>`;
const RISK=r=>/mare|ridicat|critic/i.test(r)?'bad':/mediu|moderat/i.test(r)?'warn':'good';
function pRaport(){hazards($('hz2'));const V=S.victime||[];put('vsum',V.length?`${V.length} ${V.length===1?'victimă găsită':'victime găsite'}, ${V.filter(v=>v.preluat).length} preluate de salvatori.`:'Încă nicio victimă găsită.');
put('vt',V.length?table(['Victima','Stare','Motiv','>Temperatură','>Respirație','Răspunde','>Poziție x, y'],V.map(v=>[esc(v.nr),prio(v),esc(v.motiv),v.temperatura!=null?fmt(v.temperatura,1)+' °C':'–',v.respiratie!=null?esc(v.respiratie)+' pe minut':'–',v.raspunde==null?'–':v.raspunde?'da':'nu',`${fmt(v.x,1)}; ${fmt(v.y,1)} m`])):'<p class="none">Robotul caută. Victimele apar aici după verificare.</p>');
put('risk',S.evaluare?`<p>${chip(RISK(S.risc),'Risc general: '+S.risc)}</p>`+table(['Zona','Risc','De ce'],S.evaluare.map(z=>[esc(z.nume),chip(RISK(z.risc),z.risc),Array.isArray(z.motive)?'<ul>'+z.motive.map(m=>`<li>${esc(m)}</li>`).join('')+'</ul>':esc(z.motive)])):'<p class="none">Evaluarea apare când robotul termină căutarea.</p>');
const z=S.rezultat;put('cmp',z?`<p>${z.victime} victime preluate în ${clock(z.durata)}.</p>`+table(['Ce se măsoară','>Fără robot','>Cu TRACE'],z.randuri.map(r=>[esc(r.nume),`${String(r.fara).replace('.',',')} ${esc(r.unitate)}`,`<b>${String(r.cu).replace('.',',')} ${esc(r.unitate)}</b>`]))+`<p class="muted" style="margin:10px 0 0">${esc(z.nota)}</p>`:'<p class="none">Comparația apare după ce salvatorii preiau victimele.</p>');
put('open',hasReport?`<a class="button" href="/raport" target="_blank" rel="noopener">Deschide raportul</a><br><small>${S.pdf?'PDF: '+esc(S.pdf):''}</small>`:'')}

// --- pagini
setInterval(()=>$('now').textContent=new Date().toLocaleTimeString('ro-RO'),500);
$('p-robot').innerHTML=ROBOT;$('p-senzori').innerHTML=SENSORS;$('p-imagini').innerHTML=PICS;$('p-jurnal').innerHTML=JOURNAL;
$('tabs').onclick=e=>{const b=e.target.closest('button');if(b){filter=b.dataset.k;pJurnal();$('tabs').querySelector(`[data-k=${filter}]`).focus()}};
$('csv').onclick=()=>{const a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['\ufeffNr.;Ora;Tip;Eveniment\n'+LOG.map(e=>[e.i,clock(e.t),KINDS[e.k][1],'"'+say(e.m).replace(/"/g,'""')+'"'].join(';')).join('\n')],{type:'text/csv'}));a.download=`Jurnal_${S.numar||'TRACE'}.csv`;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000)};
$('p-raport').innerHTML=REPORT;
const PAGES={misiune:pMisiune,harta:()=>{},jurnal:pJurnal,robot:pRobot,senzori:pSenzori,imagini:pImagini,raport:pRaport};
function route(){page=location.hash.slice(1);if(!PAGES[page])page='misiune';for(const k in PAGES)$('p-'+k).hidden=k!==page;document.querySelectorAll('nav a').forEach(a=>a.hash==='#'+page?a.setAttribute('aria-current','page'):a.removeAttribute('aria-current'));
const slot=$('p-'+page).querySelector('[data-slot]');if(slot||!$('map').closest('[data-slot]'))(slot||document.querySelector('[data-slot]')).append($('map'));for(const t of document.querySelectorAll('.tag'))$('map').append(t);last=0;refresh()}
addEventListener('hashchange',route);
function refresh(){bar();const slow=performance.now()-last>480;if(slow)last=performance.now();try{PAGES[page](slow)}catch(e){console.error(e)}}
addEventListener('resize',()=>{last=0;refresh()});
let ended=false;
async function poll(){let more=false;try{const r=await fetch(`/stare?p=${n}&l=${nlog}&h=${H.length}`),j=await r.json();fail=0;
addPoints(j.de_la,j.puncte);more=n<j.total;if(j.jurnal_de_la!==nlog){nlog=0;LOG=[];$('log').replaceChildren()}for(const e of j.jurnal){const li=document.createElement('li'),a=document.createElement('span'),b=document.createElement('div');a.textContent=clock(e.t);b.textContent=say(e.m);e.k=kind(e.m);e.i=LOG.push(e);li.className=KINDS[e.k][0];li.title=KINDS[e.k][1];li.append(a,b);$('log').prepend(li);nlog++}
if((j.istoric_de_la??0)!==H.length)H=[];H.push(...(j.istoric||[]));COL=j.coloane||[];if((j.foto||[]).length<FOTO.length){shown=0;far=-99;$('photos').replaceChildren()}FOTO=j.foto||[];hasReport=j.raport;
S=j.stare;if(S.t!=null)$('start').hidden=true;$('count').textContent=n?`${n.toLocaleString('ro-RO')} puncte scanate`:'Aștept primele puncte';refresh();if(S.rezultat&&!ended){ended=true;mode('whole');location.hash='raport'}if(!S.rezultat)ended=false}catch(e){fail++}$('off').hidden=fail<8;put('link',fail<8?linkChip():chip('bad','Întreruptă'));setTimeout(poll,more?30:200)}

// --- comenzi
const send=o=>fetch('/comanda',{method:'POST',body:JSON.stringify(o)}).catch(()=>{});
document.querySelectorAll('[data-b]').forEach(b=>b.onclick=()=>{send({buton:b.dataset.b});$('said').textContent=`Am trimis: ${b.textContent}`});
const orders=v=>{$('orders').hidden=!v;$('more').setAttribute('aria-expanded',v);(v?$('close'):$('more')).focus()};$('more').onclick=()=>orders($('orders').hidden);$('close').onclick=()=>orders(false);addEventListener('keydown',e=>{if(e.key==='Escape'&&!$('orders').hidden)orders(false)});
const themeText=()=>$('theme').textContent=document.documentElement.dataset.theme==='dark'?'Temă luminoasă':'Temă întunecată';themeText();$('theme').onclick=()=>{const t=document.documentElement.dataset.theme==='dark'?'light':'dark';document.documentElement.dataset.theme=t;try{localStorage.tema2=t}catch(e){}themeText()};
// vocea: recunoașterea e a browserului (Chrome sau Edge); microfonul pornește doar din buton
const SR=window.SpeechRecognition||window.webkitSpeechRecognition;let rec=null,live=false;const mic=$('mic'),said=$('said');
function setMic(v,why){live=v;mic.classList.toggle('on',v);mic.setAttribute('aria-pressed',v);mic.textContent=v?'Oprește microfonul (M)':'Pornește microfonul (M)';said.textContent=why||(v?'Ascult. Spune, de exemplu: „câte victime ai găsit?”':'Microfonul este oprit. Poți folosi butoanele.')}
function toggle(){if($('orders').hidden)orders(true);if(!SR){said.textContent='Browserul acesta nu are recunoaștere vocală. Deschide pagina în Chrome sau Edge.';return}
if(live){const r=rec;rec=null;setMic(false);r.abort();return}
const r=rec=new SR();r.lang='ro-RO';r.continuous=true;r.interimResults=false;
r.onresult=e=>{if(rec!==r)return;for(let i=e.resultIndex;i<e.results.length;i++)if(e.results[i].isFinal){const t=e.results[i][0].transcript.trim();if(S.vorbeste)continue;said.textContent=`Am auzit: „${t}”`;send({text:t})}};
r.onerror=e=>{if(rec===r&&['not-allowed','service-not-allowed','audio-capture','network','language-not-supported'].includes(e.error)){rec=null;setMic(false,{network:'Recunoașterea vocală are nevoie de internet.','audio-capture':'Nu găsesc niciun microfon.','language-not-supported':'Browserul nu recunoaște limba română. Încearcă în Chrome.'}[e.error]||'Browserul nu are voie să folosească microfonul. Permite-l din bara de adrese.')}};
r.onend=()=>{if(rec===r)setTimeout(()=>{if(rec===r)try{r.start()}catch(_){}},250)};r.start();setMic(true)}
mic.onclick=toggle;addEventListener('keydown',e=>{if(e.key.toLowerCase()==='m'&&!e.repeat&&!e.ctrlKey&&!e.metaKey&&!e.altKey)toggle()});
route();poll();frames();
