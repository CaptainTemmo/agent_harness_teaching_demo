"use strict";

const demos=[
  ["a2a-pool","A2A 服务复用","请求延迟 · P50"],
  ["role-context","角色上下文","证据 JSON · UTF-8"],
  ["mla-absorption","MLA 权重吸收","单层缓存 · 元素"],
  ["dsa-indexer","DSA 稀疏注意力","主注意力 · 位置"],
  ["turboquant","TurboQuant","键向量 · 编码字节"],
  ["peer-kv","跨实例前缀缓存","重新计算 · 块数"],
  ["neural-retrieval","神经检索服务","请求耗时 · 毫秒"]
];
const cards=new Map(), reports={};
const run=$("#perfRun"), save=$("#perfSave"), status=$("#perfState");
const controls=all(".perfControls select");
const pct=n=>(100*n).toFixed(1)+"%";
const ms=n=>n.toFixed(2)+" ms";
const sample=id=>catalog.lessons.find(c=>c.id===id).sample;
let started=false;

for(const [id,title,unit] of demos){
  const panel=el("section",undefined,"panel experiment");
  const header=el("div",undefined,"panelHead row"), link=el("a","看代码 →");
  link.href="#"+id;
  header.append(el("h2",title),link);
  const content=el("div",undefined,"testBody"), area=el("div");
  content.append(el("div",unit,"storage"),area);
  panel.append(header,content);
  cards.set(id,area);
  $("#perfCards").append(panel);
}
function show(id,headline,values,notes,warn=false){
  const body=cards.get(id);
  body.replaceChildren(el("strong",headline,warn?"caution":""));
  const peak=Math.max(...values.map(v=>v[1]),.001);
  for(const [label,value,formatted] of values){
    const row=el("div",undefined,"perfBar"),track=el("div",undefined,"track"),fill=el("i");
    fill.style.width=100*value/peak+"%";
    track.append(fill);
    row.append(el("span",label),track,el("b",formatted??value));
    body.append(row);
  }
  body.append(el("p",notes));
}
function metrics(id,r){
  if(id==="a2a-pool"){
    show(id,r.equivalent?"中位数之比 "+r.speedup.toFixed(2)+"×":"业务结果不一致",[
      ["临时服务",r.temporary.p50_ms,ms(r.temporary.p50_ms)],["常驻服务",r.pooled.p50_ms,ms(r.pooled.p50_ms)]],
      r.rounds+" 组交替测试。常驻首次 "+ms(r.cold_ms)+"，热请求 P95 为 "+ms(r.pooled.p95_ms)+"。"+
      (r.equivalent?"证据与专家结果一致，每轮 4 次 HTTP。":"请先核查差异。"),!r.equivalent);
  }else if(id==="role-context"){
    show(id,"少传 "+pct(1-r.after_bytes/r.before_bytes),[["原始",r.before_bytes],["按角色",r.after_bytes]],
      (r.equivalent?"固定动作下报告正文一致。":"报告有差异。")+"侦查员只接收行号和分组，费用仍须看模型用量。",!r.equivalent);
  }else if(id==="mla-absorption"){
    const a=r["显式缓存元素"],b=r["潜向量缓存元素"];
    show(id,"节省 "+pct(1-b/a),[["显式 K/V",a],["潜向量",b]],
      "同一输入、同一权重，输出最大绝对误差 "+r["输出最大误差"].toExponential(2)+"。未计共享权重。");
  }else if(id==="dsa-indexer"){
    const hit=r["覆盖质量"];
    show(id,"覆盖注意力权重 "+pct(hit),[["全量读取",r["索引扫描位置数"]],["稀疏读取",r["主注意力读取位置数"]]],
      "索引仍扫描 "+r["索引扫描位置数"]+" 个位置。输出最大误差 "+r["输出最大误差"].toPrecision(3)+"，选中率 "+pct(r["选中率"])+"。",hit<.95);
  }else if(id==="turboquant"){
    show(id,r.code_bits+" bit · IP 压缩比 "+r.ip.ratio.toFixed(2)+"×",
      [["FP16",r.fp16_bytes],["MSE",r.mse.bytes],["残差 IP",r.ip.bytes]],
      "内积 RMSE 为 "+r.ip.rmse+"。IP 首选位置"+(r.ip.same_top1?"不变。":"从 "+r.reference_top1+" 变为 "+r.ip.top1+"。")+
      "计入范数，排除共享矩阵。",!r.ip.same_top1);
  }else if(id==="peer-kv"){
    show(id,"少算 "+(r.local.recomputed-r.shared.recomputed)+" 块",
      [["独立 LRU",r.local.recomputed],["共享前缀",r.shared.recomputed]],
      "两实例模拟中跨实例读取 "+r.shared.transfers+" 块，输出最大误差 "+r.max_error+
      "。调高传输代价可观察重算更少却更慢的情况。",r.max_error>1e-12);
  }
}
async function measure(id,args){
  const result=await api("/api/run",{id,args});
  if(result.passed===false)throw Error("默认断言未通过，请打开课程核查结果。");
  return {args,elapsed:result.elapsed,output:result.output};
}
function updateSave(){
  save.disabled=run.disabled||warm.disabled||!Object.keys(reports).length;
}
async function compare(target){
  if(run.disabled)return;
  run.disabled=true;
  warm.disabled=true;
  updateSave();
  controls.forEach(c=>c.disabled=true);
  const overrides={"a2a-pool":{rounds:Number($("#perfRounds").value)},
    "turboquant":{bits:Number($("#perfBits").value)},"dsa-indexer":{k:Number($("#perfK").value)}};
  const comparisons=demos.slice(0,-1);
  const active=comparisons.filter(([id])=>!target||target===id);
  for(const [id] of active){
    delete reports[id];
    cards.get(id).replaceChildren(el("p","本机计算中…"));
  }
  try{
    for(const [id,title] of active){
      status.textContent="正在运行 "+title;
      try{
        const measurement=await measure(id,{...sample(id),...overrides[id]});
        metrics(id,measurement.output);
        reports[id]=measurement;
      }catch(e){cards.get(id).replaceChildren(el("p",e.message,"fail"));}
    }
    const success=comparisons.filter(([id])=>reports[id]).length;
    status.textContent=success+" / "+comparisons.length+" 项完成";
  }finally{
    controls.forEach(c=>c.disabled=false);
    run.disabled=false;
    warm.disabled=false;
    updateSave();
  }
}
const neural="neural-retrieval", warm=el("button","实测两次检索","outline");
const area=cards.get(neural);
area.append(el("strong","PyTorch + Qdrant"),el("p","用两条不同查询验证复用。首次需加载依赖、训练和建库，结果显示服务端总耗时。"));
area.after(warm);
warm.onclick=async()=>{
  warm.disabled=run.disabled=true;
  controls.forEach(c=>c.disabled=true);
  updateSave();
  delete reports[neural];
  area.replaceChildren(el("p","正在加载检索模型，首次可能需要几十秒…"));
  try{
    const params={...sample(neural),backend:"torch"};
    const a=await measure(neural,params);
    const b=await measure(neural,{...params,query:"网络 连接 拒绝"});
    const reused=b.output["服务"]["本次复用"];
    show(neural,reused?"第二次复用成功":"第二次重新建库",[
      [a.output["服务"]["本次复用"]?"热请求 A":"冷启动 A",a.elapsed,ms(a.elapsed)],
      [reused?"热请求 B":"冷启动 B",b.elapsed,ms(b.elapsed)]],
      "两条查询分别命中文档 "+a.output["重排"][0].id+" 和 "+b.output["重排"][0].id+"。单次结果含进程通信，不作为吞吐基准。",!reused);
    reports[neural]=[a,b];
  }catch(e){area.replaceChildren(el("p",e.message,"fail"));}
  finally{run.disabled=warm.disabled=false;controls.forEach(c=>c.disabled=false);updateSave();}
};
run.onclick=()=>compare();
$("#perfRounds").onchange=()=>compare("a2a-pool");
$("#perfBits").onchange=()=>compare("turboquant");
$("#perfK").onchange=()=>compare("dsa-indexer");
save.onclick=()=>{
  const link=el("a");
  link.href=URL.createObjectURL(new Blob([pretty({exportedAt:new Date().toISOString(),reports})],{type:"application/json"}));
  link.download="harness-bench.json";
  link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),1000);
};
export function openBench(){
  if(!started){started=true;compare();}
}
