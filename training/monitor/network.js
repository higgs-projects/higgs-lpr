"use strict";

const shape = dims=>dims.length?dims.map(n=>n??"?").join(" × "):"—";
let graphKey;
async function showNetwork(run) {
  // A poll can finish while the user is switching tasks. Never paint the previous task's graph.
  const key=run.run+"/"+run.exported;
  if (key===graphKey) return;
  graphKey=key;
  $("graphBody").hidden=true;
  value("graphStatus","正在读取网络结构…");
  try {
    const response=await fetch("/api/network/"+encodeURIComponent(run.run));
    if(!response.ok) throw Error();
    const graph=await response.json();
    if(graphKey!==key) return;
    value("graphStatus","");
    $("graphBody").hidden=false;
    const mode=$("graphMode");
    mode.options[1].disabled=!graph.export;
    if(!graph.export) mode.value="source";
    mode.onchange=()=>{
      const isSource=mode.value==="source";
      $("diagram").hidden=!isSource;
      $("operators").hidden=isSource;
      if(isSource) modules(graph,run);
      else operators(graph.export);
    };
    mode.onchange();
  } catch {
    if(graphKey!==key) return;
    value("graphStatus","未能加载网络，请检查训练依赖与任务配置。");
    const retry=element("button","","重试");
    retry.onclick=()=>{graphKey=null;showNetwork(run)};
    $("graphStatus").append(retry);
  }
}

function modules(graph,run) {
  const availability=graph.export?"可切换至已校验的 ONNX 算子图。":
    run.exported?"导出文件未通过校验或不可用。":"导出后可查看 ONNX 算子图。";
  value("graphTitle",label(run)+" · "+fmt(graph.params)+" 个参数");
  value("graphNote","按当前源码与任务配置构建推理网络，批量为 1，含冻结参数，省略训练辅助分支。"+availability);
  const flow=$("flow"), branches=element("div","branches","");
  const text=element("div","textBranch",""),color=element("div","colorBranch","");
  branches.append(text,color);
  flow.replaceChildren(element("div","inputShape","输入　"+shape(graph.input)));
  let initial;
  for(const node of graph.nodes){
    const button=element("button","node","");
    button.append(element("b","",node.title),element("small","",shape(node.output)));
    button.setAttribute("aria-pressed","false");
    button.onclick=()=>{
      for(const b of flow.querySelectorAll("button")) b.setAttribute("aria-pressed",b===button);
      const panel=$("inspector");
      const share=pct(node.params/graph.params);
      panel.replaceChildren(element("h2","",node.title),
        element("p","muted",fmt(node.params)+" 个参数 · 占 "+share+" · 输出 "+shape(node.output)));
      const bar=element("progress","","");
      bar.setAttribute("aria-label","参数占比");
      bar.max=graph.params;
      bar.value=node.params;
      panel.append(bar);
      const list=element("div","layers","");
      for(const layer of node.layers){
        const row=element("div","layer","");
        row.append(element("code","",layer.path),element("span","",fmt(layer.params)),
          element("small","",layer.kind),element("small","",shape(layer.input)+" → "+shape(layer.output)));
        list.append(row);
      }
      panel.append(list,element("p","muted","行内为模块参数量，父模块含子层。复用层显示最后一次调用。"));
    };
    (node.branch==="text"?text:node.branch==="color"?color:flow).append(button);
    if(!initial || node.params>initial.count) initial={count:node.params,button};
  }
  flow.append(branches);
  initial.button.click();
}

function operators(graph) {
  const {ops,inputs,outputs}=graph;
  value("graphTitle","ONNX · "+fmt(ops.length)+" 个算子");
  value("graphNote","来自该任务的已校验导出文件。选择算子查看上下游连接，省略权重常量输入。");
  const box=$("operators");
  const name=i=>i?"#"+i+"  "+ops[i-1].op:"输入  "+shape(inputs[0]);
  const menu=element("select","","");
  menu.setAttribute("aria-label","选择算子");
  const links=element("div","connections","");
  const jump=i=>{
    const button=element("button","edge",name(i));
    button.onclick=()=>{menu.value=i;menu.onchange()};
    return button;
  };
  const endpoints=element("div","endpoints","");
  for(const [j,out] of outputs.entries()){
    const btn=jump(out.index);
    btn.textContent=(j?"底色":"字符")+"输出 · "+shape(out.shape);
    endpoints.append(btn);
  }
  for(let i=0;i<=ops.length;i++) menu.add(new Option(name(i),i));
  menu.onchange=()=>{
    const i=Number(menu.value);
    const parents=ops[i-1]?.inputs||[];
    const children=ops.flatMap((op,j)=>op.inputs.includes(i)?[j+1]:[]);
    const side=(label,items)=>{
      const area=element("div","edges","");
      area.append(element("small","",label));
      if(items.length) area.append(...items.map(jump));
      else area.append(element("span","muted","—"));
      return area;
    };
    links.replaceChildren(side("上游",parents),element("strong","",name(i)),side("下游",children));
  };
  box.replaceChildren(menu,endpoints,links);
  menu.value=outputs[0].index;
  menu.onchange();
}
