"use strict";

let diagnosisKey;
async function showDiagnostics(run) {
  const key=run.run+"/"+run.diagnostics;
  if(key===diagnosisKey) return;
  diagnosisKey=key;
  $("diagBody").hidden=true;
  value("diagStatus","正在加载离线诊断…");
  try {
    const response=await fetch("/api/diagnostics/"+encodeURIComponent(run.run));
    if(!response.ok) throw Error();
    const report=await response.json();
    if(key!==diagnosisKey) return;
    renderDiagnosis(report);
    value("diagStatus","");
    $("diagBody").hidden=false;
  } catch {
    if(key!==diagnosisKey) return;
    value("diagStatus","没有与该任务权重匹配的诊断报告。");
    diagnosisKey=null;
  }
}

function renderDiagnosis(report){
  const {samples,errors,wan,chuan}=report;
  const labels=["本次","换回分类器","换回上下文","原版两者"];
  const colors={"皖川":"#ffad6e","皖皖":"#59dfc3","川川":"#93aaff"};
  const group=s=>s.truth+s.predicted;
  const avgMass=key=>{
    const rows=samples.filter(s=>group(s)===key);
    return rows.length?pct(rows.reduce((a,b)=>a+b.leftMass,0)/rows.length):"—";
  };
  value("diagScope","全量诊断 · "+fmt(report.rawErrors)+" 条皖 → 川去重后 "+fmt(errors.n)+
    " 张。有效皖牌 "+fmt(wan.n)+" 张，川牌 "+fmt(chuan.n)+" 张，另有 "+fmt(report.invalid)+" 张角点无效。上方筛选仅作用于抽样图。");
  $("swapResults").replaceChildren(...labels.map((name,i)=>{
    const row=element("tr",i===2?"highlight":"","");
    const cells=[name,fmt(errors.wan[i])+" / "+fmt(errors.n),fmt(wan.chuan[i]),pct(wan.wan[i]/wan.n),
      fmt(chuan.wan[i]),pct(chuan.chuan[i]/chuan.n)];
    row.append(...cells.map(v=>element("td","",v)));
    return row;
  }));
  const scenes=Object.entries(report.subsets);
  $("sceneFilter").replaceChildren(new Option("全部子集",""),...scenes.map(([name])=>new Option(name,name)));
  value("sceneRates","本次皖 → 川误读率　"+scenes.map(([name,r])=>
    name+" "+pct(r.n?r.chuan[0]/r.n:null)).join("　"));
  value("massNote","抽样中首槽注意力落在左侧 20% 的均值　皖 → 川 "+avgMass("皖川")+"　皖 → 皖 "+
    avgMass("皖皖")+"　川 → 川 "+avgMass("川川")+"。位置相近不能说明笔画特征相同。");
  const errorsByMargin=samples.filter(s=>group(s)==="皖川").sort((a,b)=>a.margin[0]-b.margin[0]);
  let selected=errorsByMargin[Math.floor(errorsByMargin.length/2)]||samples[0], subset, points;
  const bytes=b64=>Uint8Array.from(atob(b64),c=>c.charCodeAt(0));
  const owner=diagnosisKey;
  const raw=$("raw"),heat=$("heat"),ctx=heat.getContext("2d");
  const map=document.createElement("canvas");
  map.width=40;
  map.height=8;
  function overlay(){
    ctx.drawImage(raw,0,0);
    ctx.globalAlpha=Number($("opacity").value)/100;
    // The full 8 x 40 map spans 160 x 64. Clip it at the same boundary as the input.
    ctx.drawImage(map,0,0,480,192);
    ctx.globalAlpha=1;
  }
  async function inspect(item){
    selected=item;
    const i=subset.indexOf(item);
    value("sampleNo",item?(i+1)+" / "+subset.length:"无匹配样本");
    $("sampleContent").hidden=!item;
    $("backSample").disabled=$("nextSample").disabled=subset.length<2;
    if(!item) return;
    $("scatter").querySelector(".picked")?.classList.remove("picked");
    const point=points.get(item);
    point.classList.add("picked");
    point.parentNode.append(point);
    value("sampleInfo",item.subset+" · 标注 "+item.truth+" → 预测 "+item.predicted+
      "　首槽得分占比　皖 "+pct(item.scores[0])+"　川 "+pct(item.scores[1]));
    value("heatLabel","左侧 20% 占 "+pct(item.leftMass));
    $("votes").replaceChildren(...labels.map((label,j)=>{
      const box=element("div","","");
      const margin=item.margin[j];
      box.append(element("small","",label),element("b",item.heads[j]===item.truth?"hit":"miss",
        item.heads[j]+" "+(margin>0?"+":"")+margin.toFixed(2)));
      return box;
    }));
    const rawCtx=raw.getContext("2d");
    rawCtx.clearRect(0,0,180,192);
    ctx.clearRect(0,0,180,192);
    const bitmap=await createImageBitmap(new Blob([bytes(item.crop)],{type:"image/png"}));
    if(selected!==item || owner!==diagnosisKey){bitmap.close();return;}
    rawCtx.drawImage(bitmap,0,0,180,192);
    bitmap.close();
    const image=new ImageData(40,8);
    bytes(item.attention).forEach((v,k)=>image.data.set([255,Math.round(v*.95),36,Math.round(255*Math.sqrt(v/255))],4*k));
    map.getContext("2d").putImageData(image,0,0);
    overlay();
  }
  function draw(){
    const mode=Number($("projection").value),scene=$("sceneFilter").value,filter=$("groupFilter").value;
    subset=samples.filter(s=>(!scene || s.subset===scene) && (!filter || group(s)===filter));
    const svg=document.createElementNS("http://www.w3.org/2000/svg","svg");
    svg.setAttribute("viewBox","0 0 540 310");
    function add(tag,attrs,label){
      const el=document.createElementNS(svg.namespaceURI,tag);
      for(const [k,v] of Object.entries(attrs)) el.setAttribute(k,v);
      if(label) el.textContent=label;
      svg.append(el);
      return el;
    }
    // Preserve the same axes and scale when toggling the two context variants or filtering.
    const all=samples.flatMap(s=>mode?s.xy.slice(1):[s.xy[0]]);
    function scale(axis,start,end){
      const values=all.map(p=>p[axis]),min=Math.min(...values),max=Math.max(...values);
      return v=>start+(v-min)/(max-min||1)*(end-start);
    }
    const x=scale(0,42,523),y=scale(1,279,17);
    for(let i=0;i<5;i++){
      add("line",{x1:28,y1:13+i*68,x2:535,y2:13+i*68});
      add("line",{x1:30+i*125,y1:9,x2:30+i*125,y2:287});
    }
    add("text",{x:1,y:15},"PC2");
    add("text",{x:502,y:305},"PC1");
    points=new Map();
    for(const s of subset){
      const [a,b]=s.xy[mode];
      const circle=add("circle",{cx:x(a),cy:y(b),r:4,fill:colors[group(s)]});
      circle.onclick=()=>inspect(s);
      points.set(s,circle);
    }
    $("scatter").replaceChildren(svg);
    $("legend").replaceChildren(...Object.keys(colors).map(key=>
      element("b","group"+key,"● "+key[0]+" → "+key[1]+"　"+subset.filter(s=>group(s)===key).length)));
    value("pcaNote","点击圆点查看样本。128 维首槽投影至二维，解释方差 "+pct(report.variance[mode])+
      "。两种上下文共用坐标。按组抽样共 "+samples.length+" 张，点数不代表实际比例。");
    inspect(subset.includes(selected)?selected:subset[0]);
  }
  $("projection").onchange=$("sceneFilter").onchange=$("groupFilter").onchange=draw;
  $("backSample").onclick=()=>inspect(subset[(subset.indexOf(selected)+subset.length-1)%subset.length]);
  $("nextSample").onclick=()=>inspect(subset[(subset.indexOf(selected)+1)%subset.length]);
  $("opacity").oninput=overlay;
  draw();
}
