"use strict";

// Fetch only on demand. A late response from a previous selection cannot replace this run.
let analysisKey, analysisRequest;
async function showAnalysis(run) {
  const info=run.analysis;
  const key=run.run+"/"+JSON.stringify(info);
  if(key===analysisKey) return;
  analysisKey=key;
  analysisRequest?.abort();
  $("analysisBody").hidden=true;
  const messages={
    waiting:livePhases.includes(run.phase)?"等待训练和评测完成。诊断任务会单独读取导出的权重。":
      "本次任务尚未完成评测，没有自动生成诊断。",
    unavailable:"缺少已校验的导出权重，无法生成诊断。",
    queued:"等待离线诊断。服务器按队列逐个生成，其他环境可手动运行诊断命令。",
    building:"正在用 CPU 生成诊断"+(info.seen?" · 已处理 "+info.seen+" 张":"…"),
    failed:"诊断生成失败，请检查独立诊断服务日志。训练结果不受影响。",
    ready:"正在加载诊断样本…"
  };
  value("analysisState",messages[info.state]);
  if(info.state!=="ready") return;
  analysisRequest=new AbortController();
  try {
    const response=await fetch("/api/analysis/"+encodeURIComponent(run.run),{signal:analysisRequest.signal});
    if(!response.ok) throw Error();
    const report=await response.json();
    if(key!==analysisKey) return;
    if(report.digest!==info.digest || report.model!==run.model) throw Error();
    renderAnalysis(report);
    value("analysisState","");
    $("analysisBody").hidden=false;
  } catch {
    if(key!==analysisKey) return;
    value("analysisState","未能加载与当前模型匹配的诊断数据，请重试。");
    analysisKey=null;
  }
}

function renderAnalysis(report) {
  const samples=report.samples, published=!!active.published;
  const all=samples.flatMap(s=>s.pairs.map(([pos,idx])=>({
    s,pos,idx,token:s.tokens[idx],a:s.truth[pos-1]||"∅",b:s.predicted[idx]||"∅"
  })));
  const unique=items=>[...new Set(items)];
  const options=(id,items,label=x=>x)=>$(id).replaceChildren(...items.map(x=>new Option(label(x),x)));
  options("datasetPick",["",...unique(samples.map(s=>s.source))],x=>sources[x]||x||"全部");
  options("subsetPick",["",...unique(samples.map(s=>s.subset||"-")).sort()],x=>x==="-"?"未分类":x||"全部");
  options("positionPick",unique(all.map(d=>d.pos)).sort((a,b)=>(a||99)-(b||99)),
    x=>x===1?"首字":x?"第 "+x+" 位":"多读字符");
  const attention=report.model==="svtr"?"末层多头注意力":"空间注意力";
  const kinds=["attention","cam"].filter(k=>all.some(d=>d.token?.[k]));
  options("mapKind",kinds,k=>k==="cam"?"Grad-CAM":attention);
  $("mapKind").disabled=kinds.length<2;
  let base=[], subset=[], cursor=0, painted=0;
  let selectedCell;
  const same=d=>d.a===d.b;
  const chosen=id=>$(id).value;

  // Use the same aligned first character as the matrix. Preserve source and subset filters.
  function prefixShortcut(id, truth, predicted) {
    const button=$(id);
    const count=all.filter(({s,pos,a,b})=>pos===1 && a===truth && b===predicted &&
      (!chosen("datasetPick") || s.source===chosen("datasetPick")) &&
      (!chosen("subsetPick") || (s.subset||"-")===chosen("subsetPick"))).length;
    button.disabled=!count;
    button.textContent=truth+" → "+predicted+" ("+count+")";
    button.onclick=()=>{
      $("positionPick").value="1";
      $("matchPick").value="";
      regroup();
      $("truthPick").value=truth;
      $("predictionPick").value=predicted;
      filter();
    };
  }

  // Keep the entire position's matrix visible when drilling down to a single pair.
  function regroup() {
    prefixShortcut("wanChuan","皖","川");
    prefixShortcut("chuanWan","川","皖");
    base=all.filter(({s,pos})=>pos===+chosen("positionPick") &&
      (!chosen("datasetPick") || s.source===chosen("datasetPick")) &&
      (!chosen("subsetPick") || (s.subset||"-")===chosen("subsetPick")));
    const counts=new Map(), totals=new Map();
    for(const {a,b} of base) {
      counts.set(a+b,(counts.get(a+b)||0)+1);
      totals.set(a,(totals.get(a)||0)+1);
    }
    const order=(a,b)=>(totals.get(b)||0)-(totals.get(a)||0);
    const rows=unique(base.map(d=>d.a)).sort(order);
    const cols=unique(base.map(d=>d.b)).sort(order);
    options("truthPick",["",...rows],x=>x||"全部");
    options("predictionPick",["",...cols],x=>x||"全部");
    const table=document.createElement("table"), head=table.createTHead().insertRow();
    for(const col of ["↓→",...cols]) head.append(element("th","",col));
    const body=table.createTBody();
    for(const a of rows) {
      const row=body.insertRow();
      row.append(element("th","",a));
      for(const b of cols) {
        const cell=row.insertCell(), n=counts.get(a+b);
        if(!n) continue;
        const btn=element("button",a===b?"hit":"miss",n);
        btn.title=a+" → "+b+" · "+n+" 次";
        btn.setAttribute("aria-label",btn.title);
        btn.dataset.pair=a+b;
        btn.onclick=()=>{
          $("truthPick").value=a;
          $("predictionPick").value=b;
          $("matchPick").value="";
          filter();
        };
        cell.append(btn);
      }
    }
    value("pairCount",base.filter(d=>!same(d)).length+" / "+base.length+" 处差异");
    $("matrix").replaceChildren(base.length?table:element("p","muted","该条件下没有样本"));
    $("matrix").scrollTo(0,0);
    filter();
  }
  function filter() {
    const a=chosen("truthPick"), b=chosen("predictionPick"), m=chosen("matchPick");
    subset=base.filter(d=>(!a||d.a===a) && (!b||d.b===b) &&
      (!m || (m==="plate"?d.s.truth!==d.s.predicted:same(d)===(m==="right"))));
    selectedCell?.removeAttribute("aria-pressed");
    selectedCell=[...$("matrix").querySelectorAll("button")].find(btn=>btn.dataset.pair===a+b);
    selectedCell?.setAttribute("aria-pressed","true");
    value("sampleScope","分层抽样 "+samples.length+" 张 · 当前 "+new Set(subset.map(d=>d.s)).size+
      " 张，"+subset.length+" 个字符位置 · 仅供诊断"+(published?"，不代表全量评测成绩":"，全量成绩见训练概览的评测结果"));
    cursor=0;
    plot();
    inspect();
  }
  function plot() {
    const method=chosen("method");
    const points=base.map(d=>d.token?.[method]).filter(Boolean);
    const svg=document.createElementNS("http://www.w3.org/2000/svg","svg");
    svg.setAttribute("viewBox","0 0 510 292");
    function scale(axis,span) {
      const vals=points.map(p=>p[axis]), min=Math.min(...vals), max=Math.max(...vals);
      return p=>15+span*(max===min?0.5:(p[axis]-min)/(max-min));
    }
    const x=scale(0,480), y=scale(1,262);
    let count=0;
    for(const [i,d] of subset.entries()) {
      const p=d.token?.[method];
      if(!p) continue;
      const circle=document.createElementNS(svg.namespaceURI,"circle");
      circle.setAttribute("cx",x(p));
      circle.setAttribute("cy",292-y(p));
      circle.setAttribute("r",same(d)?3.6:4.7);
      circle.setAttribute("class",same(d)?"hit":"miss");
      circle.dataset.i=i;
      const tip=document.createElementNS(svg.namespaceURI,"title");
      tip.textContent=d.a+" → "+d.b+" · "+d.s.truth+" → "+d.s.predicted;
      circle.append(tip);
      circle.onclick=()=>{cursor=i;inspect();};
      svg.append(circle);
      count++;
    }
    value("vecCount",count+" 个点");
    value("vecNote",count<subset.length?(subset.length-count)+" 处漏读或缺少投影":"点击散点查看裁图");
    $("vectors").replaceChildren(count?svg:element("span","muted","没有可投影的字符特征"));
    mark();
  }
  function mark() {
    $("vectors").querySelector(".selected")?.classList.remove("selected");
    const point=$("vectors").querySelector('[data-i="'+cursor+'"]');
    if(point){point.classList.add("selected");point.parentElement.append(point);}
  }
  function bitmap(s) {
    return createImageBitmap(new Blob([Uint8Array.from(atob(s.crop),c=>c.charCodeAt(0))],{type:"image/jpeg"}));
  }
  function paintHeat() {
    const d=subset[cursor], canvas=$("sampleHeat");
    const ctx=canvas.getContext("2d");
    ctx.drawImage($("sampleCrop"),0,0);
    const kind=chosen("mapKind"), map=d.token?.[kind];
    $("mapOpacity").disabled=!map;
    if(!map) {
      value("mapNote",!d.token?"漏读，没有对应输出时间步。":"该字符没有可用热力图，显示原裁图。");
      return;
    }
    const [h,w,data]=map, bytes=atob(data), layer=document.createElement("canvas");
    layer.width=w; layer.height=h;
    const c=layer.getContext("2d"), image=c.createImageData(w,h);
    for(let i=0;i<bytes.length;i++) {
      const level=bytes.charCodeAt(i);
      image.data.set([255,220-level*.7,50,level],4*i);
    }
    c.putImageData(image,0,0);
    ctx.save();
    ctx.globalAlpha=+$("mapOpacity").value/100;
    ctx.drawImage(layer,0,0,canvas.width,canvas.height);
    ctx.restore();
    value("mapNote",w+" × "+h+" · "+(kind==="cam"?"预测字符的正梯度加权响应":
      report.ctc?"末层 8 个头和对应列 3 行的平均注意力":"该字符槽的空间注意力")+"，按单图峰值归一化");
  }
  function caption(id,title,number,idx) {
    const el=$(id);
    el.replaceChildren(title+" ");
    for(const [i,ch] of [...number].entries()) el.append(element(i===idx?"b":"span","",ch));
    if(idx==null || idx<0) el.append(element("b","miss"," ∅"));
  }
  function sequence(d) {
    value("sequenceTitle",report.ctc?"CTC 解码时间步":"字符槽输出");
    const steps=d.s.steps.map(([ch,top,blank],i)=>{
      const box=element("div",i===d.token?.t?"focus":"","");
      box.title="第 "+(i+1)+" 步 · "+ch+" "+pct(top)+" · 空白 "+pct(blank);
      const bar=document.createElement("progress");
      bar.value=top;
      box.append(element("small","",i+1),element("b",ch==="#"?"muted":"",ch),bar,element("small","",Math.round(top*100)+"%"));
      return box;
    });
    $("stepChart").replaceChildren(...steps);
    const focus=$("stepChart").querySelector(".focus");
    if(focus) $("stepChart").scrollLeft=focus.offsetLeft-$("stepChart").offsetLeft-$("stepChart").clientWidth/2;
    value("sequenceNote",(d.token?"选中第 "+(d.token.t+1)+" 步 · "+d.b+" "+pct(d.s.steps[d.token.t][1])+"。":"")+
      "每步显示最高概率字符和概率，# 表示空白。"+(report.ctc?"连续相同字符合并，空白隔开时保留重复字符。":""));
  }
  async function inspect() {
    const version=++painted, d=subset[cursor];
    mark();
    $("exampleBody").hidden=!d;
    $("prevExample").disabled=$("nextExample").disabled=subset.length<2;
    value("exampleIndex",d?(cursor+1)+" / "+subset.length+" · "+(sources[d.s.source]||d.s.source)+
      " · "+(d.s.subset||"未分类")+" · "+d.a+" → "+d.b:"没有符合筛选条件的样本");
    if(!d) return;
    const [w,h]=report.size;
    for(const canvas of [$("sampleCrop"),$("sampleHeat")]) {
      canvas.width=w*3;
      canvas.height=h*3;
    }
    caption("truthText","标注",d.s.truth,d.pos-1);
    caption("predText","预测",d.s.predicted,d.idx);
    sequence(d);
    const start=Math.max(0,Math.min(cursor-3,subset.length-7));
    $("thumbs").replaceChildren(...subset.slice(start,start+7).map(({s},j)=>{
      const button=element("button","",""), canvas=document.createElement("canvas");
      button.title=s.truth+" → "+s.predicted;
      button.setAttribute("aria-label",button.title);
      button.setAttribute("aria-pressed",j+start===cursor);
      button.onclick=()=>{cursor=start+j;inspect();};
      canvas.width=w; canvas.height=h;
      bitmap(s).then(img=>{canvas.getContext("2d").drawImage(img,0,0);img.close();});
      button.append(canvas);
      return button;
    }));
    const thumb=$("thumbs").querySelector('[aria-pressed=true]');
    if(thumb) $("thumbs").scrollLeft=thumb.offsetLeft-$("thumbs").offsetLeft-$("thumbs").clientWidth/2+thumb.offsetWidth/2;
    const img=await bitmap(d.s);
    if(version===painted){
      $("sampleCrop").getContext("2d").drawImage(img,0,0,w*3,h*3);
      paintHeat();
    }
    img.close();
  }
  for(const id of ["datasetPick","subsetPick","positionPick"]) $(id).onchange=regroup;
  for(const id of ["truthPick","predictionPick","matchPick"]) $(id).onchange=filter;
  $("clearPair").onclick=()=>{$("truthPick").value=$("predictionPick").value="";filter();};
  $("clearPick").onclick=()=>{
    for(const id of ["datasetPick","subsetPick","positionPick","matchPick"]) $(id).selectedIndex=0;
    regroup();
  };
  $("method").onchange=plot;
  $("mapKind").onchange=$("mapOpacity").oninput=paintHeat;
  $("nextExample").onclick=()=>{cursor=(cursor+1)%subset.length;inspect();};
  $("prevExample").onclick=()=>{cursor=(cursor+subset.length-1)%subset.length;inspect();};
  $("matchPick").value="";
  regroup();
}
