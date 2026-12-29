"use strict";
const $ = id => document.getElementById(id);
const names = {svtr:"SVTR-T", cnn_ctc:"CNN + CTC", spatial_attention:"SpatialAttention", translprnet:"TransLPRNet"};
const sources = {ccpd2019:"CCPD2019", ccpd2020:"CCPD2020", crpd:"CRPD", clpd:"CLPD", cblprd:"CBLPRD · 合成", internal:"内部测试"};
const fmt = n => n == null ? "—" : n.toLocaleString("en-US");
const pct = n => n == null ? "—" : (n * 100).toFixed(2) + "%";
const time = epoch => new Date(epoch * 1000).toLocaleTimeString("zh-CN", {hour12:false});
const value = (id, text) => { $(id).textContent = text; };
const needed = x => Math.max(0, x.plates - Math.floor(x.plates / 200) - x.exact);
let runs = [], active, paused = false, fetching = false, tab = "batches";
const states = {running:"执行中",waiting:"等待中",complete:"已完成",failed:"运行异常",interrupted:"已中断",planned:"未启动",blocked:"前置任务异常"};
const arms = {frozen:"冻结字符上下文",slow:"上下文低学习率",isolated:"首字独立建模",gated:"首字残差门控",attention:"注意力层解冻",last:"末段解冻",full:"全网络解冻",prefix:"首字独立监督",confusion:"易混淆汉字",jitter:"裁框扰动",combined:"联合优化",B:"省份配额",C:"场景分层",D:"字符形变",E:"特殊牌补抽",F:"联合优化"};
const stageNames = {frozen:"字符上下文消融",attention:"逐层解冻",prefix:"省份汉字专项",B:"三模型消融"};
let queues = [], follow = true;
function element(tag, cls, text) {
  const el = document.createElement(tag);
  el.className=cls;
  el.textContent=text;
  return el;
}
function jobTitle(job) {
  const net = names[job.network] || job.network;
  const arm = arms[job.arm] || job.arm;
  return job.arm.length===1 ? net+" · "+job.arm+" 组 · "+arm : arm;
}
function stageDetail(q) {
  if (q.state==="waiting") return q.after ? "等待 "+q.after+" 完成" : "等待调度";
  if (q.state==="blocked") return "请检查 "+q.after;
  if (q.state==="complete") return "训练和评测已完成";
  if (q.state==="failed") return "执行失败，请检查队列日志";
  if (q.state==="interrupted") return "队列未运行，进度已保留";
  if (q.state==="planned") return "尚未启动队列";
  if (q.step==="verifying") return "校验训练数据与模型权重";
  if (q.step==="preparing_crops") return "准备车牌裁图";
  const job = q.jobs.find(j=>j.run===q.current);
  const row = runs.find(r=>r.run===q.current);
  const title = job ? jobTitle(job) : names[q.network];
  if (q.step==="evaluating")
    return [title, job?"评测中":"基线评测", sources[q.source]].filter(Boolean).join(" · ");
  if (q.step==="training") {
    const epoch = row?.current?.epoch || row?.epochs.at(-1)?.epoch;
    return [title, row?.phase||"启动训练", epoch && epoch+" / "+row.goal+" 轮"].filter(Boolean).join(" · ");
  }
  return "准备实验";
}
function renderQueues() {
  $("queues").hidden=!queues.length;
  const counts = new Map();
  const stages=[], groups=[];
  for (const q of queues) {
    const state=states[q.state], card=element("div","stage","");
    card.dataset.state=q.state;
    const label=element("div","row","");
    const labelText = q.gpu == null ? q.key : "GPU " + q.gpu + " · " + q.key;
    label.append(element("strong","",labelText),element("span","stage-state",state));
    const jobs=element("div","group","");
    const total=q.jobs.length;
    let done=0;
    for (const job of q.jobs) {
      const row=runs.find(r=>r.run===job.run);
      const current=job.run===q.current;
      const finished=q.state==="complete" || row?.phase==="已完成";
      if (finished) done++;
      const status=finished?"已完成":current?state:"待执行";
      counts.set(status,(counts.get(status)||0)+1);
      const phase=finished?"已完成":current?(q.state==="running" ? row?.phase||"准备中" : state):"待执行";
      const item=element(row?"button":"div","job","");
      item.append(element("span","",jobTitle(job)),element("small","",phase));
      if (current && q.state==="running") item.classList.add("current");
      if (row) {
        item.title="查看 "+job.run;
        item.onclick=()=>{
          follow=current && q.state==="running";
          $("run").value=job.run;
          render(true);
          document.querySelector("article").scrollIntoView({block:"start"});
        };
      }
      jobs.append(item);
    }
    const title=stageNames[q.jobs[0]?.arm]||"训练任务";
    const heading=element("div","row","");
    heading.append(element("span","",title),element("small","",total ? "已完成 "+done+" / "+total+" 组" : ""));
    card.append(label,heading,element("div","stage-detail",stageDetail(q)));
    stages.push(card);
    jobs.prepend(element("strong","",q.key));
    groups.push(jobs);
  }
  const labels=["执行中","待执行","已完成",...counts.keys()];
  value("summary",[...new Set(labels)].filter(s=>counts.has(s)).map(s=>s+" "+counts.get(s)+" 组").join("　"));
  $("stages").replaceChildren(...stages);
  $("jobs").replaceChildren(...groups);
}
$("expand").onclick=()=>{
  const show=$("jobs").hidden;
  $("jobs").hidden=!show;
  $("expand").setAttribute("aria-expanded",show);
  value("expand",show?"收起明细":"展开明细");
};
function selectRun(previous){
  const current=queues.find(q=>q.state==="running" && runs.some(r=>r.run===q.current))?.current;
  const selected=(follow && current) || (runs.some(r=>r.run===previous) && previous) || runs[0]?.run;
  $("run").replaceChildren(...runs.map(r=>new Option(r.run,r.run)));
  if (selected) $("run").value=selected;
  render(previous!==selected);
}
$("follow").onclick=()=>{follow=true;selectRun($("run").value)};
function stat(id, n, unit) {
  const em = document.createElement("em");
  em.textContent = " " + unit;
  $(id).replaceChildren(String(n), em);
}
function plot(id, points, color, format, xLabel, target = false) {
  const box = $(id);
  if (!points.length) { box.textContent = "暂无记录"; return; }
  const w = box.clientWidth, h = box.clientHeight, left = 49, right = w - 23, top = 19, bottom = h - 30;
  if (w < 100) return;
  const data = points.map(p => p[1]);
  let low = Math.min(...data), high = Math.max(...data);
  if (target) high = Math.max(high, 0.995);
  const span = Math.max(high - low, target ? 0.005 : high * 0.1, 0.0001);
  low = Math.max(0, low - span * .12);
  high = Math.min(target ? 1 : Infinity, high + span * .17);
  const x = i => points.length > 1 ? left + (right-left)*i/(points.length-1) : (left+right)/2;
  const y = n => bottom - (bottom-top)*(n-low)/(high-low);
  const svg = document.createElementNS("http://www.w3.org/2000/svg","svg");
  const add = (tag, props, text) => {
    const el = document.createElementNS(svg.namespaceURI,tag);
    for (const [k,v] of Object.entries(props)) el.setAttribute(k,v);
    if (text != null) el.textContent = text;
    svg.append(el);
    return el;
  };
  const label = (tx,ty,s,anchor="end",fill="#9aaec3") => add("text",{x:tx,y:ty,"text-anchor":anchor,fill},s);
  const line = (ty,stroke,dash="") => add("line",{x1:left,x2:right,y1:ty,y2:ty,stroke,"stroke-dasharray":dash});
  for (let i=0;i<=4;i++) {
    const v = low + i*(high-low)/4;
    if (target && Math.abs(y(v)-y(.995)) < 15) continue;
    line(y(v),"#273645");
    label(left-8,y(v)+4,target ? (100*v).toFixed(span<.02?2:1)+"%" : Number(v.toPrecision(3)));
  }
  if (target) {
    line(y(.995),"#c69659","5 5");
    label(left-8,y(.995)+4,"99.5%","end","#f4c278");
  }
  const every = Math.ceil(points.length / Math.max(2, Math.floor((right-left)/47)));
  const poly = points.map((p,i) => x(i)+","+y(p[1])).join(" ");
  add("polygon",{points:left+","+bottom+" "+poly+" "+right+","+bottom,fill:color,opacity:points.length>1?.07:0});
  add("polyline",{points:poly,fill:"none",stroke:color,"stroke-width":2.25,"stroke-linejoin":"round"});
  points.forEach(([step,v],i)=>{
    if (i%every===0 && (points.length-i>every || i===0) || i===points.length-1)
      label(x(i),bottom+19,xLabel(step),"middle");
    add("circle",{cx:x(i),cy:y(v),r:3.6,fill:"#131d2a",stroke:color,"stroke-width":2});
  });
  const dot = add("circle",{cy:0,cx:0,r:5,fill:color,stroke:"#14202e","stroke-width":1.5});
  const highlight = i => {
    const [key,n] = points[i];
    dot.setAttribute("cx",x(i)); dot.setAttribute("cy",y(n));
    value(id === "loss" ? "lossLabel" : "valLabel",format(key,n));
  };
  svg.onpointermove = event => {
    const px = event.clientX-svg.getBoundingClientRect().left;
    highlight(Math.min(points.length-1,Math.max(0,Math.round((px-left)/(right-left)*(points.length-1)))));
  };
  svg.onpointerleave = () => highlight(points.length-1);
  highlight(points.length-1);
  box.replaceChildren(svg);
}
function charts(){
  if (!active) return;
  const metric = $("metric").value, plate = metric === "plate";
  const points = active.epochs.map(e=>[e.epoch,plate ? e.exact/e.plates : e[metric]]).filter(p=>Number.isFinite(p[1]));
  plot("validation",points,"#59dfc3",(i,y)=>"第 "+i+" 轮  ·  "+pct(y)+(plate?"    /    整牌目标 99.50%":""),n=>"E"+n,plate);
  if (!points.length) value("valLabel","每轮验证结束后更新");
  const live = $("period").value==="live";
  const epoch = active.batches.at(-1)?.epoch;
  const series = live ? active.batches.filter(b=>b.epoch===epoch).map(b=>[b.seen,b.loss])
                      : active.epochs.filter(e=>e.loss != null).map(e=>[e.epoch,e.loss]);
  plot("loss",series,"#a8b5ff",(i,v)=> (live?"第 "+epoch+" 轮 · "+fmt(i)+" 块":"第 "+i+" 轮")+"  ·  平均损失 "+v.toFixed(5),
       n=>live?(n>=1000?Number((n/1000).toFixed(1))+"k":n):"E"+n);
  if (!series.length) value("lossLabel","该实验暂无对应的损失值");
}
function details(){
  if (!active) return;
  document.querySelectorAll("nav button").forEach(b=>b.setAttribute("aria-pressed",b.dataset.tab===tab));
  let headers, rows;
  if (tab==="batches") {
    headers=["轮次","已处理 / 本轮配额","进度","本轮平均损失","车牌 / 秒"];
    rows=active.batches.slice().reverse().map(b=>["第 "+b.epoch+" 轮",fmt(b.seen)+" / "+fmt(b.budget),pct(b.seen/b.budget),b.loss.toFixed(5),b.speed.toFixed(1)]);
  } else if(tab==="epochs"){
    headers=["轮次","整牌准确率","正确 / 总数","省份首字","底色","平均损失"];
    rows=active.epochs.slice().reverse().map(e=>["第 "+e.epoch+" 轮"+(e.epoch===active.selected?" · 最佳":""),pct(e.exact/e.plates),fmt(e.exact)+" / "+fmt(e.plates),pct(e.province_accuracy),pct(e.color_accuracy),e.loss?.toFixed(5)??"—"]);
  } else {
    headers=["数据集","整牌准确率","正确 / 总数","错误数","达到 99.5% 还需认对"];
    rows=active.tests.map(t=>[sources[t.source],pct(t.exact/t.plates),fmt(t.exact)+" / "+fmt(t.plates),fmt(t.plates-t.exact),fmt(needed(t))]);
  }
  const row = (fields,tag) => {
    const tr=document.createElement("tr");
    for (const f of fields) {
      const cell=document.createElement(tag);
      cell.textContent=f;
      tr.append(cell);
    }
    if (fields[0].endsWith("最佳")) tr.className="highlight";
    return tr;
  };
  document.querySelector("thead").replaceChildren(row(headers,"th"));
  document.querySelector("tbody").replaceChildren(...rows.map(r=>row(r,"td")));
  $("empty").hidden=rows.length>0;
  value("empty", tab==="tests"?"训练与导出完成后，按数据集逐项显示评测结果。":"暂无这类记录，可查看其他标签。");
}
function render(changed=false){
  $("follow").hidden=follow || !queues.length;
  active=runs.find(r=>r.run===$("run").value);
  if(!active) return;
  const r=active, best=r.epochs.find(e=>e.epoch===r.selected), cur=r.current;
  const epoch=cur?.epoch??r.epochs.at(-1)?.epoch??0;
  const ratio=cur?cur.seen/cur.budget:1;
  value("title",names[r.model]??r.model);
  value("status",r.phase);
  $("status").dataset.active=["训练中","评测中","准备中","颜色训练与导出","导出中"].includes(r.phase);
  const recovery = r.restart_epoch ? "从第 "+r.restart_epoch+" 轮权重续训" : r.parent ? "完整断点续训" : null;
  value("info",[r.device?.toUpperCase(),"批量 "+r.batch,recovery,"最新记录 "+time(r.updated)].filter(Boolean).join("   ·   "));
  stat("epoch",epoch,"/ "+r.goal+" 轮");
  $("progress").value=Math.max(0,(epoch-1+ratio)/r.goal);
  value("counts",cur? "本轮 "+pct(ratio)+" · "+fmt(cur.seen)+" 块": "已完成 "+r.epochs.length+" 轮验证");
  value("accuracy",best?pct(best.exact/best.plates):"—");
  value("best",best?"第 "+best.epoch+" 轮 · "+fmt(best.exact)+" / "+fmt(best.plates):"等待首次验证");
  stat("gap",best?Math.max(0,99.5-best.exact/best.plates*100).toFixed(2):"—","个百分点");
  value("needed",best? (needed(best)?"验证集还需认对 "+fmt(needed(best))+" 块":"验证集已达标"):"按验证集整牌计算");
  stat("speed",cur?cur.speed.toFixed(1):"—","块 / 秒");
  value("saved",r.saved?"断点保存 "+time(r.saved):"已完成 "+r.tests.length+" 项评测");
  if(changed) {
    tab=["已完成","评测中"].includes(r.phase)?"tests":r.batches.length?"batches":"epochs";
    $("period").value=cur?"live":"epochs";
  }
  charts();
  details();
}
async function refresh(){
  if(paused||fetching) return;
  fetching=true;
  try {
    const res=await fetch("/api/dashboard",{cache:"no-store"});
    if(!res.ok) throw Error();
    const next=await res.json();
    if(paused) return;
    const changed=JSON.stringify(runs)!==JSON.stringify(next.runs) || JSON.stringify(queues)!==JSON.stringify(next.queues);
    runs=next.runs;
    queues=next.queues;
    $("message").hidden=runs.length>0;
    document.querySelector("article").hidden=!runs.length;
    if(!runs.length) value("message","等待识别实验生成训练记录");
    if(changed){
      renderQueues();
      selectRun($("run").value);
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
$("run").onchange=()=>{follow=false;render(true)};
$("metric").onchange=charts;
$("period").onchange=charts;
document.querySelectorAll("nav button").forEach(b=>b.onclick=()=>{tab=b.dataset.tab;details()});
window.addEventListener("resize",charts);
refresh();
setInterval(refresh,5000);
