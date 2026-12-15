'use strict';
const $ = id => document.getElementById(id);
const names = {ALL:'Tất cả vùng',Great_Plains:'Đại Bình nguyên',Mountain_West:'Miền núi phía Tây',Northeast:'Đông Bắc',Pacific_NW:'Tây Bắc Thái Bình Dương',Southeast:'Đông Nam',Southwest:'Tây Nam'};
const fmt=(n,d=3)=>n.toLocaleString('vi-VN',{minimumFractionDigits:d, maximumFractionDigits:d});
const signed=(n,d=3)=>(n>0?'+':'')+fmt(n,d);
let variable='ppt', rows=[], base=7, unit='mm', layer=1;
const subset=r=>DATA.points.filter(p=>r==='ALL'||p[1]===r);
const offset=v=>v==='ppt'?7:10;
function stats(points,v,method){
  const a=offset(v), n=points.length, mean=points.reduce((s,p)=>s+p[a],0)/n;
  let se=0,ae=0,bias=0,total=0;
  for(const p of points){
    const e=p[a+method]-p[a];
    se+=e*e; ae+=Math.abs(e); bias+=e; total+=(p[a]-mean)**2;
  }
  return {n,r2:1-se/total,rmse:Math.sqrt(se/n),mae:ae/n,bias:bias/n};
}
function verify(){
  let count=0;
  const keys=new Set();
  for(const ref of DATA.refs){
    const m=stats(subset(ref.region),ref.variable,ref.method==='JEPA'?1:2);
    if(m.n!==Number(ref.n))throw Error('Số điểm khác bảng gốc');
    keys.add([ref.region,ref.variable,ref.method].join('/'));
    for(const k of ['r2','rmse','mae','bias']){
      if(!(Math.abs(m[k]-Number(ref[k]))<=1e-8))throw Error('Chênh lệch '+ref.region+' • '+k);
      count++;
    }
  }
  if(count!==112||keys.size!==28)throw Error('Thiếu nhóm chỉ số');
  return count;
}
const map=$('geo'), frame=$('frame'), tip=$('tip');
$('land').setAttribute('d',DATA.land);
let zoom=1,cx=477,cy=209,drag=null;
function view(){
  cx=Math.max(-3+480/zoom,Math.min(957-480/zoom,cx));
  cy=Math.max(-68+277/zoom,Math.min(486-277/zoom,cy));
  map.setAttribute('viewBox',[cx-480/zoom,cy-277/zoom,960/zoom,554/zoom].join(' '));
  for(const dot of $('nodes').children)dot.setAttribute('r',3.6/Math.sqrt(zoom));
  tip.hidden=true;
}
$('plus').onclick=()=>{zoom=Math.min(8,zoom*1.6);view()};
$('minus').onclick=()=>{zoom=Math.max(1,zoom/1.6);view()};
$('home').onclick=()=>{zoom=1;view()};
function inspect(e){
  const p=rows[e.target.dataset.i];
  if(!p){tip.hidden=true;return}
  const box=frame.getBoundingClientRect();
  tip.innerHTML='<b>'+p[0]+' · '+p[2]+'</b><br>'+fmt(p[4],3)+'° N · '+fmt(-p[3],3)+'° W<br>PRISM &nbsp; '+fmt(p[base],2)+' '+unit+'<br>JEPA &nbsp; '+fmt(p[base+1],2)+' '+unit+'<br>Sai số &nbsp; '+signed(p[base+1]-p[base],2)+' '+unit;
  tip.hidden=false;
  tip.style.left=Math.max(3,Math.min(e.clientX-box.left+12,box.width-tip.offsetWidth-3))+'px';
  tip.style.top=Math.max(3,Math.min(e.clientY-box.top+8,box.height-tip.offsetHeight-4))+'px';
}
map.onpointerdown=e=>{inspect(e);drag=[e.clientX,e.clientY,cx,cy];map.setPointerCapture(e.pointerId)};
map.onpointermove=e=>{
  if(!drag){inspect(e);return}
  const scale=map.getScreenCTM().a;
  if(Math.hypot(e.clientX-drag[0],e.clientY-drag[1])>3){
    cx=drag[2]-(e.clientX-drag[0])/scale;cy=drag[3]-(e.clientY-drag[1])/scale;view();
  }
};
map.onlostpointercapture=map.onpointerup=map.onpointercancel=()=>{drag=null};
map.onpointerleave=e=>{if(e.pointerType==='mouse')tip.hidden=true};
function draw(){
  layer=Number($('layer').value);
  const colors=layer===3?['#47bef6','#e7f3ec','#ff7846']:['#7e9bfd','#3ddbdc','#91e3ad','#ffe16b','#ff8754'];
  const val=p=>layer===3?p[base+1]-p[base]:p[base+layer];
  let a=Math.min(...rows.map(val)),b=Math.max(...rows.map(val));
  if(layer===3){b=Math.max(-a,b);a=-b}
  function color(v){
    const t=(v-a)/(b-a)*(colors.length-1),i=Math.min(Math.floor(t),colors.length-2);
    const rgb=j=>colors[j].slice(1).match(/../g).map(s=>parseInt(s,16));
    return 'rgb('+rgb(i).map((c,k)=>Math.round(c+(rgb(i+1)[k]-c)*(t-i))).join(',')+')';
  }
  $('low').textContent=fmt(a,1);$('high').textContent=fmt(b,1);
  $('unit').textContent=(layer===3?'Sai số':variable==='ppt'?'Lượng mưa':'Nhiệt độ')+' ('+unit+')';
  $('scale').style.background='linear-gradient(90deg,'+colors.join(',')+')';
  const negative=variable==='ppt'?rows.filter(p=>p[8]<0).length:0;
  $('warning').textContent=negative?'Viền hồng đánh dấu '+negative+' ước lượng mưa âm, không có ý nghĩa vật lý.':'';
  $('nodes').innerHTML=rows.map((p,i)=>'<circle data-i="'+i+'" cx="'+p[5]+'" cy="'+p[6]+'" fill="'+color(val(p))+'" '+(variable==='ppt'&&p[8]<0?'stroke="#ff7794" stroke-width="2"':'')+'/>').join('');
  view();
}
function render(){
  const r=$('region').value;
  base=offset(variable);unit=variable==='ppt'?'mm':'°C';rows=subset(r);
  const m=stats(rows,variable,1),prev=stats(rows,variable,2),diff=m.r2-prev.r2;
  $('count').textContent=fmt(rows.length,0)+' VỊ TRÍ KIỂM TRA';
  $('r2').textContent=fmt(m.r2,4);$('delta').textContent=signed(diff,4);
  $('delta').className=diff<0?'negative':'';
  $('metrics').innerHTML=['r2','rmse','mae','bias'].map((key,i)=>{
    const title=['R²','RMSE','MAE','Độ lệch'][i]+(i?' ('+unit+')':'');
    const n=i?(variable==='ppt'?2:3):4;
    return '<tr><td>'+title+'</td><td>'+fmt(m[key],n)+'</td><td>'+fmt(prev[key],n)+'</td></tr>';
  }).join('');
  $('explain').textContent='Tại '+(r==='ALL'?'toàn bộ vùng kiểm tra':names[r])+', JEPA '+(diff>=0?'cải thiện':'làm giảm')+' R² '+fmt(Math.abs(diff),4)+' so với mốc năm trước.'+(m.r2<0?' R² âm cho thấy sai số lớn hơn khi dùng giá trị trung bình.':'');
  $('regionTitle').textContent='R² '+(variable==='ppt'?'lượng mưa':'nhiệt độ')+' theo vùng';
  $('regions').innerHTML=Object.keys(names).slice(1).map(key=>{
    const v=stats(subset(key),variable,1).r2;
    return '<button class="regionrow '+(r===key?'active':'')+'" data-key="'+key+'"><span>'+names[key]+'</span><span class="track"><i style="left:'+(20+Math.min(0,v)*80)+'%;width:'+Math.abs(v)*80+'%;'+(v<0?'background:#bb502e':'')+'"></i></span><b>'+fmt(v)+'</b></button>';
  }).join('');
  for(const btn of $('variables').children)btn.setAttribute('aria-pressed',btn.dataset.v===variable);
  $('result').textContent='Tính trực tiếp từ từng cặp quan sát và ước lượng.';
  draw();
}
for(const [id,label] of Object.entries(names))$('region').add(new Option(label,id));
$('region').onchange=()=>{zoom=1;render()};
$('regions').onclick=e=>{const b=e.target.closest('button');if(b){$('region').value=b.dataset.key;$('region').onchange();$('demo').scrollIntoView()}};
$('variables').onclick=e=>{if(e.target.dataset.v){variable=e.target.dataset.v;render()}};
$('layer').onchange=draw;
$('check').onclick=()=>{
  render();
  try{$('result').textContent='✓ '+verify()+'/112 chỉ số khớp bảng gốc Climate9704.'}
  catch(err){$('result').textContent=err.message}
};
$('csv').onclick=()=>{
  const data=['patch_id,region,state,lon,lat,variable,unit,observed_2023,JEPA,persistence_2022,error',...rows.map(p=>[...p.slice(0,5),variable,unit,...p.slice(base,base+3),p[base+1]-p[base]].join(','))];
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob(['\ufeff'+data.join('\r\n')],{type:'text/csv;charset=utf-8'}));
  a.download='Climate9704-'+variable+'-'+$('region').value+'.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000);
};
function chart(){
  const x=i=>48+i*4.15,y=v=>175-(v-.08)*1030,history=DATA.history;
  const i=+$('epoch').value-1;
  const path=history.map((v,j)=>(j?'L':'M')+x(j)+' '+y(v)).join(' ');
  $('curve').innerHTML=[.08,.12,.16,.20].map(v=>'<path stroke="#dbe5e2" d="M48 '+y(v)+'h412"/><text x="6" y="'+(y(v)+4)+'">'+fmt(v,2)+'</text>').join('')+
    '<path fill="#e5f3ed" fill-opacity=".7" d="'+path+'V175H48Z"/><path fill="none" stroke="#007461" stroke-width="2.5" d="'+path+'"/>'+
    [1,20,40,60,80,100].map(v=>'<text x="'+x(v-1)+'" y="197" text-anchor="middle">'+v+'</text>').join('')+
    '<path stroke="#d37735" stroke-dasharray="4 4" d="M'+x(i)+' 28V175"/><circle fill="#bd551d" cx="'+x(i)+'" cy="'+y(history[i])+'" r="5"/>';
  $('epochVal').textContent=(i+1)+' / 100 · '+fmt(history[i],6);
}
$('epoch').oninput=chart;render();chart();
