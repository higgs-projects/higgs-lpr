"use strict";
const $ = id => document.getElementById(id);
let names = {};
const sources = {ccpd2019:"CCPD2019", ccpd2020:"CCPD2020", crpd:"CRPD", cblprd:"CBLPRD · 合成", internal:"内部测试"};
const fmt = n => n == null ? "—" : n.toLocaleString("en-US");
const pct = n => n == null ? "—" : (n * 100).toFixed(2) + "%";
const time = epoch => new Date(epoch * 1000).toLocaleTimeString("zh-CN", {hour12:false});
const value = (id, text) => { $(id).textContent = text; };
const needed = x => Math.max(0, x.plates - Math.floor(x.plates / 200) - x.exact);
let runs = [], active, paused = false, fetching = false, tab = "epochs";
const arms = {classifier:"只调分类器", conv_frozen:"冻结上下文卷积",feature:"首字特征约束",conv_feature:"冻结卷积与特征约束",frozen:"冻结字符上下文",slow:"上下文低学习率",isolated:"首字独立建模",gated:"首字残差门控",attention:"注意力层解冻",last:"末段解冻",full:"全网络解冻",prefix:"首字独立监督",confusion:"易混淆汉字",jitter:"裁框扰动",combined:"联合优化",B:"省份配额",C:"场景分层",D:"字符形变",E:"特殊牌补抽",F:"联合优化"};
let queues = [];
function element(tag, cls, text) {
  const el = document.createElement(tag);
  el.className=cls;
  el.textContent=text;
  return el;
}
function renderPending(model) {
  // A queue can advance before the dashboard sees the new run's first log.
  const recorded=new Set(runs.map(r=>r.run));
  const groups=[];
  let count=0;
  for(const q of queues) {
    if(!["waiting","planned","running"].includes(q.state)) continue;
    const current=q.state==="running" ? q.jobs.findIndex(j=>j.run===q.current) : -1;
    const list=document.createElement("ol");
    for(const job of q.jobs.slice(current+1)) {
      if(job.network!==model || recorded.has(job.run)) continue;
      recorded.add(job.run);
      const title=arms[job.arm] || job.arm;
      list.append(element("li","",job.arm.length===1 ? job.arm+" 组 · "+title : title));
      count++;
    }
    if(!list.childElementCount) continue;
    const dependency=q.state==="waiting" && q.after ? "等待 "+q.after+" 完成" : "";
    const gpu=q.gpu==null ? "" : "GPU "+q.gpu;
    groups.push(element("small","",[q.key,gpu,dependency].filter(Boolean).join(" · ")),list);
  }
  $("queues").hidden=!count;
  value("summary",count+" 项");
  $("jobs").replaceChildren(...groups);
}

const livePhases = ["训练中","验证中","提取训练特征","提取验证特征","评测中","准备中","颜色训练与导出","导出中"];
const label = r => names[r.model] || r.model;
const remembered = new Map();
function selectRun(previous, requested){
  const menu=$("run"), model=$("model");
  const current=queues.find(q=>q.state==="running" && runs.some(r=>r.run===q.current))?.current;
  const preferred=runs.find(r=>r.run===previous) || runs.find(r=>r.run===current) ||
    runs.find(r=>r.current && livePhases.includes(r.phase)) ||
    runs.find(r=>livePhases.includes(r.phase)) || runs[0];
  const type=requested || preferred.model;
  const choices=[...new Set(runs.map(r=>r.model))].sort((a,b)=>label({model:a}).localeCompare(label({model:b})));
  if(JSON.stringify(choices)!==model.dataset.choices){
    model.replaceChildren(...choices.map(k=>new Option(names[k]||k,k)));
    model.dataset.choices=JSON.stringify(choices);
  }
  model.value=type;
  const entries=runs.filter(r=>r.model===type);
  const groups=[["当前任务",entries.filter(r=>livePhases.includes(r.phase))],
    ["历史训练",entries.filter(r=>!r.published && !livePhases.includes(r.phase))],
    ["已发布模型",entries.filter(r=>r.published)]].filter(([,items])=>items.length);
  const selected=entries.find(r=>r.run===previous) || (!requested && preferred) || groups[0][1][0];
  const signature=JSON.stringify(groups.map(([key,items])=>[key,items.map(r=>[r.run,r.phase,r.analysis?.state])]));
  if(menu.dataset.signature!==signature){
    menu.replaceChildren(...groups.map(([key,items])=>{
      const group=document.createElement("optgroup");
      group.label=key+" · "+items.length;
      for(const row of items){
        const date=new Date(row.updated*1000).toLocaleDateString("zh-CN",{month:"2-digit",day:"2-digit"});
        const title=(row.published?row.label:row.run)+" · "+row.phase+
          (key==="历史训练"?" · "+date:"")+(row.analysis?.state==="ready"?" · 可诊断":"");
        group.append(new Option(title,row.run));
      }
      return group;
    }));
    menu.dataset.signature=signature;
  }
  menu.value=selected.run;
  remembered.set(type,selected.run);
  render(active?.run!==selected.run);
}
function card(r) {
  const box=$("primary");
  const last=r.epochs.at(-1), done=last?.epoch||0, cur=r.current;
  const best=r.epochs.find(e=>e.epoch===r.selected);
  const title=element("div","row model","");
  const phase=element("span","phase",r.phase);
  phase.dataset.live=livePhases.includes(r.phase);
  title.append(element("strong","",label(r)),phase,element("small","",
      [r.gpu!=null?"GPU "+r.gpu:r.device?.toUpperCase(),r.batch && "批量 "+r.batch,time(r.updated)].filter(Boolean).join(" · ")));
  const metrics=element("div","metrics","");
  const feature=Object.entries(r.features||{}).find(([,v])=>!v.done);
  const speed=feature?.[1].speed??cur?.speed;
  function stat(key,num) {
    const cell=element("div","","");
    cell.append(element("small","",key),element("b","",num));
    metrics.append(cell);
  }
  stat(cur?"训练轮次":"已验证轮次",(cur?.epoch??done)+" / "+r.goal);
  stat(best?"最佳整牌 · 第 "+best.epoch+" 轮":"最佳整牌",best?pct(best.exact/best.plates):"—");
  stat(speed!=null?"速度 · 块/秒":"最近验证整牌",speed!=null?speed.toFixed(1):last?pct(last.exact/last.plates):"—");
  if(speed!=null) stat("最近验证整牌",last?pct(last.exact/last.plates):"—");
  const config=[r.recipe && "配方 "+r.recipe,
    r.sampling==="province_balanced"?"省份均衡":r.sampling,
    r.budget && "每轮 "+fmt(r.budget)+" 块",r.seed!=null && "种子 "+r.seed,
    r.guidance && "邻字辅助监督"].filter(Boolean);
  box.replaceChildren(title);
  if(config.length) box.append(element("p","muted config",config.join(" · ")));
  box.append(metrics);
  function track(key,n,total) {
    const line=element("div","track","");
    line.append(element("span","",key),element("span","",total?pct(n/total):"总数未知"));
    const bar=element("progress","","");
    bar.setAttribute("aria-label",key);
    if (total) {bar.max=total;bar.value=n}
    box.append(line,bar);
  }
  if (feature) {
    const [split,f]=feature;
    track((split==="train"?"训练集":"验证集")+"特征 · "+fmt(f.seen)+(f.budget?" / "+fmt(f.budget):"")+" 块",f.seen,f.budget);
  } else if (cur) {
    track("本轮 · "+fmt(cur.seen)+" / "+fmt(cur.budget)+" 块",cur.seen,cur.budget);
  } else if (r.evaluation && (r.phase==="评测中" || r.evaluation.stage==="done")) {
    const e=r.evaluation;
    const line=element("div","track","");
    line.append(element("span","",evaluationLabel(r)),element("span","","已出报告 "+r.tests.length+" / "+e.order.length));
    box.append(line);
    if(e.seen!=null) track("本库进度",e.seen,e.budget);
  } else if (r.phase==="评测中" || r.tests.length) {
    box.append(element("p","muted","已出报告 "+r.tests.length+" 项"));
  } else {
    track("已完成 "+done+" 轮验证"+(done<r.goal && r.phase==="训练中" && !r.batches.length?" · 仅轮末更新":""),done,r.goal);
  }
  const notes=[];
  if (cur) notes.push("累计完成 "+pct((cur.epoch-1+cur.seen/cur.budget)/r.goal));
  if (best) notes.push("最佳 "+fmt(best.exact)+" / "+fmt(best.plates),needed(best)?
    "距 99.5% 差 "+((.995-best.exact/best.plates)*100).toFixed(2)+" 个百分点 · "+fmt(needed(best))+" 块":"验证集达到 99.5%");
  if (r.saved) notes.push("断点 "+time(r.saved));
  if (r.parent) notes.push(r.restart_epoch?"从第 "+r.restart_epoch+" 轮权重续训":"完整断点续训");
  for (const [split,f] of Object.entries(r.features||{})) {
    if (f.done) notes.push((split==="train"?"训练":"验证")+"特征 "+fmt(f.seen)+" 块 ✓");
  }
  const line=element("div","notes muted","");
  line.append(...notes.map(s=>element("span","",s)));
  if (notes.length) box.append(line);
}

// Use actual epoch / sample numbers for the x-axis. A missing measurement stays missing.
function plot(id, series, {target=false, percent=false, xLabel, describe, empty}) {
  const box=$(id), caption=$(id==="loss"?"lossLabel":"valLabel");
  const steps=[...new Set(series.flatMap(s=>s.points.map(p=>p[0])))].sort((a,b)=>a-b);
  box.replaceChildren();
  caption.replaceChildren();
  box.onkeydown=box.onpointermove=box.onpointerleave=null;
  if (!steps.length) { box.textContent=empty; return; }
  const w=box.clientWidth,h=box.clientHeight,left=54,right=w-20,top=18,bottom=h-28;
  if (right<=left || bottom<=top) return;
  const values=series.flatMap(s=>s.points.map(p=>p[1]));
  const min=Math.min(...values),max=Math.max(...values,target ? .995 : 0);
  const span=Math.max(max-min,percent ? .002 : max*.1,.0001);
  const low=Math.max(0,min-span*.12),high=Math.min(percent?1:Infinity,max+span*.16);
  const x=k=>steps.length===1?(left+right)/2:left+(right-left)*(k-steps[0])/(steps.at(-1)-steps[0]);
  const y=v=>bottom-(bottom-top)*(v-low)/(high-low);
  const svg=document.createElementNS("http://www.w3.org/2000/svg","svg");
  function add(tag,attrs,text) {
    const el=document.createElementNS(svg.namespaceURI,tag);
    for(const [k,v] of Object.entries(attrs)) el.setAttribute(k,v);
    if(text!=null) el.textContent=text;
    svg.append(el);
    return el;
  }
  function tick(v,str,goal=false) {
    const color=goal?"#f4c278":"#9aaec3";
    add("line",{x1:left,x2:right,y1:y(v),y2:y(v),stroke:goal?"#bf905a":"#293a4c","stroke-dasharray":goal?"4 4":""});
    add("text",{x:left-8,y:y(v)+4,"text-anchor":"end",fill:color},str);
  }
  for(let i=0;i<5;i++){
    const v=low+(high-low)*i/4;
    if(target && Math.abs(y(v)-y(.995))<15) continue;
    tick(v,percent?(100*v).toFixed(span<.02?2:1)+"%":Number(v.toPrecision(3)));
  }
  if(target) tick(.995,"99.5%",true);
  let prev=-Infinity;
  for(const k of steps) {
    if(k!==steps.at(-1) && (x(k)-prev<41 || right-x(k)<40)) continue;
    add("text",{x:x(k),y:bottom+19,"text-anchor":"middle",fill:"#9aaec3"},xLabel(k));
    prev=x(k);
  }
  for(const s of series) {
    const points=s.points.map(([k,n])=>x(k)+","+y(n)).join(" ");
    add("polyline",{points,stroke:s.color,"stroke-width":s.faint?1:2.2,opacity:s.faint ? .45 : 1,fill:"none"});
    if(!s.faint && s.points.length<40)
      for(const [k,n] of s.points) add("circle",{cx:x(k),cy:y(n),r:3.3,fill:s.color,stroke:"#131d2a"});
  }
  const cursor=add("line",{y1:top,y2:bottom,stroke:"#72879e","stroke-dasharray":"3 3"});
  const dots=series.map(s=>add("circle",{r:s.faint?3:5,fill:s.color,stroke:"#101925","stroke-width":1.5}));
  const latest=steps.length-1;
  let selected=latest;
  function highlight(i) {
    selected=Math.max(0,Math.min(steps.length-1,i));
    const k=steps[selected];
    cursor.setAttribute("x1",x(k));cursor.setAttribute("x2",x(k));
    const nums=series.map((s,j)=>{
      const v=s.points.find(p=>p[0]===k)?.[1];
      dots[j].style.display=v==null?"none":"";
      if(v!=null){dots[j].setAttribute("cx",x(k));dots[j].setAttribute("cy",y(v))}
      return v;
    });
    caption.replaceChildren(...describe(k,nums));
  }
  box.onpointermove=e=>{
    const px=e.clientX-box.getBoundingClientRect().left;
    highlight(steps.reduce((i,k,j)=>Math.abs(x(k)-px)<Math.abs(x(steps[i])-px)?j:i,0));
  };
  box.onpointerleave=()=>highlight(latest);
  box.onkeydown=e=>{
    if(e.key==="ArrowLeft" || e.key==="ArrowRight"){
      e.preventDefault();highlight(selected+(e.key==="ArrowLeft"?-1:1));
    }
  };
  box.append(svg);
  highlight(latest);
}
function charts() {
  if(!active || active.published || $("overview").hidden) return;
  const metric=$("metric").value,plate=metric==="plate";
  $("target").parentElement.hidden=!plate;
  const points=active.epochs.map(e=>[e.epoch,plate?e.exact/e.plates:e[metric]]).filter(p=>Number.isFinite(p[1]));
  plot("validation",[{points,color:"#59dfc3"}],{
    percent:true,target:plate && $("target").checked,xLabel:n=>"E"+n,empty:"暂无该指标的验证记录",
    describe:(k,[v])=>{
      const items=["第 "+k+" 轮",element("b","",pct(v))];
      const prev=points.find(p=>p[0]===k-1)?.[1];
      if(prev!=null) items.push("较上轮 "+(v>=prev?"+":"")+((v-prev)*100).toFixed(3)+" 个百分点");
      return items;
    }
  });
  const live=$("period").value==="live";
  const epoch=active.batches.at(-1)?.epoch;
  const raw=live?active.batches.filter(b=>b.epoch===epoch).map(b=>[b.seen,b.loss]):
    active.epochs.filter(e=>Number.isFinite(e.loss)).map(e=>[e.epoch,e.loss]);
  const alpha=Number($("smoothing").value);
  value("smoothingValue",alpha.toFixed(2));
  const loss=[{points:raw,color:"#59dfc3",faint:alpha>0}];
  if(alpha){
    let prev=raw[0]?.[1];
    const smooth=raw.map(([k,v])=>[k,prev=prev*alpha+v*(1-alpha)]);
    loss.push({points:smooth,color:"#59dfc3"});
  }
  plot("loss",loss,{
    xLabel:n=>live?(n>=1000?Number((n/1000).toFixed(1))+"k":n):"E"+n,
    empty:active.epochs.length?"此任务未记录该周期的损失":"等待训练批次",
    describe:(k,[v,s])=>[(live?"第 "+epoch+" 轮 · "+fmt(k)+" 块":"第 "+k+" 轮"),
      "原始 "+v.toFixed(5),s==null?"":element("b","","平滑 "+s.toFixed(5))]
  });
}
function evaluationLabel(r) {
  const e=r.evaluation;
  if(!e) return "已完成 "+r.tests.length+" 项评测";
  if(e.stage==="done") return "评测完成 · "+({ready:"待确认发布",awaiting_review:"待人工复核",failed:"未通过验收"})[e.acceptance];
  if(e.stage==="acceptance") return "正在汇总验收结果";
  const stage=sources[e.stage] || "内部基线复测";
  const prefix=stage+" · ";
  if(e.seen!=null) return prefix+fmt(e.seen)+" / "+fmt(e.budget)+" 块 · 暂时整牌 "+pct(e.seen?e.exact/e.seen:null);
  return prefix+(e.budget?"共 "+fmt(e.budget)+" 块 · ":"")+"暂无批次记录，整库完成后显示成绩";
}
function details(){
  if (!active) return;
  document.querySelectorAll("[data-tab]").forEach(b=>b.setAttribute("aria-pressed",b.dataset.tab===tab));
  let headers, rows;
  const e=active.evaluation, live=active.phase==="评测中";
  if(tab==="epochs"){
    headers=["轮次","状态","已处理","平均损失","块 / 秒","整牌准确率","正确 / 总数","省份首字","底色"];
    const epochs=new Map(active.epochs.map(r=>[r.epoch,r]));
    const cur=active.current;
    if(cur && !epochs.has(cur.epoch)) epochs.set(cur.epoch,cur);
    rows=[...epochs.values()].reverse().map(r=>{
      const running=r===cur;
      const speed=running?r.speed:(r.trained && r.seconds?r.trained/r.seconds:null);
      return ["第 "+r.epoch+" 轮", running?(r.seen===r.budget?"验证中":pct(r.seen/r.budget)):
        (r.epoch===active.selected?"最佳":"已验证"),running?fmt(r.seen)+" / "+fmt(r.budget):fmt(r.trained),
        r.loss?.toFixed(5)??"—",speed?.toFixed(1)??"—",pct(r.plates?r.exact/r.plates:null),
        r.plates?fmt(r.exact)+" / "+fmt(r.plates):"—",pct(r.province_accuracy),pct(r.color_accuracy)];
    });
  } else {
    headers=["数据集","状态","整牌全对","正确 / 总数","距 99.5%"];
    const keys=e?[...e.order,"reference"]:active.tests.map(t=>t.source);
    rows=keys.flatMap(key=>{
      const data=key==="reference"?e.reference:active.tests.find(t=>t.source===key);
      const current=live && e?.stage===key;
      const state=data?"已完成":current?e.seen!=null?"进行中 · "+pct(e.seen/e.budget):"评测中":"待评测";
      const t=data || (current && e.seen?{exact:e.exact,plates:e.seen}:null);
      const overall=[sources[key]||"内部基线复测",state,t?(data?"":"暂时 ")+pct(t.exact/t.plates):"—",
        t?fmt(t.exact)+" / "+fmt(t.plates):"—",data?fmt(needed(data))+" 块":"—"];
      const parts=Object.entries(data?.subsets||{}).map(([label,a])=>[
        (sources[key]||key)+" / "+label,"子集",pct(a.plates?a.exact/a.plates:null),
        fmt(a.exact)+" / "+fmt(a.plates), "—"
      ]);
      return [overall,...parts];
    });
  }
  // Keep the current epoch's DOM row even when the final validation replaces its batch data.
  const table=document.querySelector("#overview .details table");
  function sync(parent,records,tag){
    const old=new Map([...parent.rows].map(tr=>[tr.dataset.key,tr]));
    records.forEach((fields,i)=>{
      const key=active.run+"/"+tab+"/"+fields[0];
      const tr=old.get(key)||document.createElement("tr");
      old.delete(key);
      if(!tr.dataset.key) tr.dataset.key=key;
      if(parent.rows[i]!==tr) parent.insertBefore(tr,parent.rows[i]||null);
      fields.forEach((f,j)=>{
        const cell=tr.cells[j]||tr.appendChild(document.createElement(tag));
        if(cell.textContent!==f) cell.textContent=f;
      });
      while(tr.cells.length>fields.length) tr.deleteCell(-1);
      tr.classList.toggle("highlight",fields[1]==="最佳" || fields[1]==="评测中" || fields[1].startsWith("进行中"));
    });
    for(const tr of old.values()) tr.remove();
  }
  sync(table.tHead,[headers],"th");
  sync(table.tBodies[0],rows,"td");
  $("empty").hidden=rows.length>0;
  value("empty",tab==="tests"?"等待评测报告":"等待首轮训练记录");
}
function render(changed=false){
  const previous=active;
  active=runs.find(r=>r.run===$("run").value);
  if(!active) return;
  renderPending(active.model);
  if(active.published){
    const header=element("div","row model","");
    header.append(element("strong","",label(active)),element("span","phase","已发布"),
      element("small","",active.label+" · 独立抽样诊断，无训练曲线"));
    $("primary").replaceChildren(header);
  } else card(active);
  for(const view of ["overview","network"]) document.querySelector('[data-view="'+view+'"]').hidden=!!active.published;
  $("analysisTab").hidden=!active.analysis;
  $("diagnosticTab").hidden=!active.diagnostics;
  const tabButton=document.querySelector('#views [aria-pressed="true"]');
  if(tabButton.hidden || (previous?.published && changed && !active.published)){
    document.querySelector(active.published?'[data-view="analysis"]':'[data-view="overview"]').click();
  }
  if(!$("analysis").hidden) showAnalysis(active);
  if(!$("diagnosis").hidden) showDiagnostics(active);
  if(active.published) return;
  if(!$("network").hidden) showNetwork(active);
  if(changed || (previous?.phase!==active.phase && active.phase==="评测中")) {
    tab=["已完成","评测中"].includes(active.phase)?"tests":"epochs";
    $("period").value=active.current?"live":"epochs";
  }
  charts();
  details();
}
$("smoothing").oninput=charts;
$("target").onchange=charts;
for(const btn of document.querySelectorAll(".zoom")){
  btn.onclick=()=>{
    const expanded=btn.closest("section").classList.toggle("expanded");
    btn.setAttribute("aria-pressed",expanded);
    btn.textContent=expanded?"×":"⛶";
    charts();
  };
}
document.addEventListener("keydown",e=>{
  if(e.key==="Escape") document.querySelector(".expanded .zoom")?.click();
});
async function refresh(){
  if(paused||fetching) return;
  fetching=true;
  try {
    const res=await fetch("/api/dashboard",{cache:"no-store"});
    if(!res.ok) throw Error();
    const next=await res.json();
    names=next.titles || {};
    next.runs.push(...(next.published||[]));
    if(paused) return;
    const changed=JSON.stringify(runs)!==JSON.stringify(next.runs) || JSON.stringify(queues)!==JSON.stringify(next.queues);
    runs=next.runs;
    queues=next.queues;
    $("message").hidden=runs.length>0;
    document.querySelector("article").hidden=!runs.length;
    if(!runs.length) value("message","等待识别实验生成训练记录");
    if(changed){
      if(runs.length) selectRun($("run").value);
      else {active=null; $("queues").hidden=true;}
    }
    value("poll","更新于 "+new Date().toLocaleTimeString("zh-CN",{hour12:false}));
  } catch {
    value("poll","连接中断");
    $("message").hidden=false;
    value("message","暂时无法更新，请检查本机看板服务。");
  } finally {fetching=false;}
}
$("toggle").onclick=()=>{
  paused=!paused;
  value("toggle",paused?"恢复刷新":"暂停刷新");
  value("poll",paused?"已暂停显示更新":"刷新中");
  if(!paused) refresh();
};
$("model").onchange=()=>selectRun(remembered.get($("model").value),$("model").value);
$("run").onchange=()=>selectRun($("run").value);
for(const button of document.querySelectorAll("[data-view]")){
  button.onclick=()=>{
    for(const b of document.querySelectorAll("[data-view]")){
      b.setAttribute("aria-pressed",b===button);
      $(b.dataset.view).hidden=b!==button;
    }
    if(button.dataset.view==="network") showNetwork(active);
    else if(button.dataset.view==="analysis") showAnalysis(active);
    else if(button.dataset.view==="diagnosis") showDiagnostics(active);
    else charts();
  };
}
$("metric").onchange=charts;
$("period").onchange=charts;
document.querySelectorAll("[data-tab]").forEach(b=>b.onclick=()=>{tab=b.dataset.tab;details()});
window.addEventListener("resize",charts);
refresh();
setInterval(refresh,5000);
