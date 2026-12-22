"use strict";

const canvas=$("#labPixels"), ctx=canvas.getContext("2d",{willReadFrequently:true});
const graph=$("#labGraph"), state=$("#labState"), log=$("#labTrace ol"), cursor=$("#labScreen i");
const step=$("#labStep"), go=$("#labGo"), reset=$("#labReset");
const order=$("#labOrder"), fault=$("#labFault"), caption=$("#labCaption");
const reader=$("#labReader");
const sample=id=>catalog.lessons.find(c=>c.id===id).sample;
const books=["105","207","309"];
let phase, layout, target, observed, plan, swapped, opened, busy=false, initialized=false;

function screen(labels,hidden){
  ctx.fillStyle="#111c38";
  ctx.fillRect(0,0,120,72);
  labels.forEach((label,index)=>{
    const y=labels.length===1?28:4+24*index;
    ctx.fillStyle=labels.length===1?"#107b75":"#4154cf";
    ctx.fillRect(6,y,108,16);
    ctx.fillStyle="#89aafa";
    ctx.fillRect(12,y+5,6,6);
    ctx.fillStyle="#283f9a";
    ctx.fillRect(14,y+5,1,6);
    ctx.fillStyle="#a8c7fc";
    for(let i=0;i<4;i++)ctx.fillRect(103+i,y+4+i,1,8-2*i);
    ctx.fillStyle="#ffffff";
    [...label].forEach((number,pos)=>{
      if(hidden===label && pos===2)return;
      [...catalog.glyphs[Number(number)]].forEach((bit,i)=>{
        if(bit==="1")ctx.fillRect(49+pos*8+(i%3)*2,y+3+Math.floor(i/3)*2,2,2);
      });
    });
  });
  canvas.setAttribute("aria-label","手册编号 "+labels.map(n=>n===hidden?n.slice(0,2)+"?":n).join("、"));
  cursor.hidden=true;
}
function observe(){
  // Read the actual canvas. No book identifiers, element selectors or positions enter this API.
  const rgba=ctx.getImageData(0,0,120,72).data;
  return Array.from({length:72},(_,y)=>{
    let line="";
    for(let x=0;x<120;x++){
      const i=4*(y*120+x);
      line+=rgba[i]>230?"2":rgba[i+1]<50?"0":"1";
    }
    return line;
  });
}
function record(text){log.append(el("li",text));}
function finish(ok,reason){
  phase="ended";
  state.textContent=ok?"验收通过":"已停止";
  state.className=ok?"success":"warning";
  record(reason);
}
function enable(){
  for(const item of [reset,order,fault,reader])item.disabled=busy;
  step.disabled=go.disabled=busy||phase==="ended";
}
function prepare(){
  phase="search";
  swapped=false;
  target=opened=plan=observed=null;
  layout=[...books];
  screen(layout);
  caption.textContent="手册列表 · 120 × 72 像素 · 仅控制此画布";
  graph.replaceChildren(el("p","等待查询 "+order.value,"studioLead"),
    el("p","从工单、故障信号、服务目录逐跳检索。仅当手册唯一且证据完整时才允许点击。","storage"));
  state.textContent="等待检索";
  state.className="";
  log.replaceChildren(el("li","任务为 "+order.value+" 打开对应的排障手册。"));
  if(reader.value==="model")record("首次识别会在本机 CPU 训练图文双编码器，之后复用权重。");
  enable();
}
function showPath(result){
  graph.replaceChildren();
  if(!result.target){
    graph.append(el("p",result.answer,"studioLead warning"));
    for(const layer of result.layers)graph.append(el("p",layer.relation+" · "+(layer.entities.join("、")||"无匹配"),"pathStep"));
    return;
  }
  graph.append(el("p",result.path[0].src,"studioLead"));
  for(const edge of result.path){
    const line=el("div",undefined,"pathStep");
    line.append(el("span","↓ "+edge.relation),el("b",edge.dst),el("small","D"+edge.docs[0]));
    graph.append(line);
  }
  graph.append(el("p","BM25 前三篇为 "+result.bm25_top3.map(i=>"D"+i).join("、")+
    (result.bm25_complete?"，也能串起证据。":"，未能串起完整证据。"),"storage"));
}

// The executor consumes a click in canvas coordinates and never forwards it to another element.
canvas.addEventListener("click",event=>{
  if(phase!=="dispatch"||!busy)return;
  const box=canvas.getBoundingClientRect();
  const x=(event.clientX-box.left)*120/box.width, y=(event.clientY-box.top)*72/box.height;
  if(x<6||x>=114)return;
  const at=layout.findIndex((_,i)=>y>=4+24*i&&y<20+24*i);
  if(at<0)return;
  opened=layout[(at+(fault.value==="wrong_detail"?1:0))%layout.length];
  screen([opened]);
  caption.textContent="详情页 · 等待重新读取手册编号";
  phase="verify";
});
async function advance(){
  if(phase==="search"){
    const args=structuredClone(sample("graph-rag"));
    args.question=order.value+" 应该参阅哪份手册？";
    const index=["ord-801","ord-802","ord-803"].indexOf(order.value);
    if(index>=0 && fault.value==="missing")args.documents.splice(6+index,1);
    if(index>=0 && fault.value==="conflict"){
      const entity=args.documents[6+index].split(" ")[0];
      args.documents.push(entity+" 参阅 RB-"+books[(index+1)%3]+"。");
    }
    const {output:r}=await api("/api/run",{id:"graph-rag",args});
    showPath(r);
    if(!r.target)return finish(false,r.answer+"。没有发送点击。");
    target=r.target;
    record("图谱给出唯一候选 "+target+"，引用 "+r.citations.map(i=>"D"+i).join("、")+"。");
    if(fault.value==="occluded")screen(layout,target.slice(3));
    phase="locate";
    state.textContent="等待定位";
  }else if(phase==="locate"){
    observed=observe();
    if(reader.value==="model")state.textContent="正在加载模型并识别";
    plan=await api("/api/vision",{instruction:"打开 "+target,frame:observed,reader:reader.value});
    if(plan.training&&!swapped){
      const {before,after,total}=plan.training;
      record("图文双编码器 · 同字模噪声测试集，训练前后识别正确 "+before+" → "+after+" / "+total+"。");
    }
    if(plan.action!=="click")return finish(false,plan.reason+"，取消操作。");
    cursor.style.left=plan.x/120*100+"%";
    cursor.style.top=plan.y/72*100+"%";
    cursor.hidden=false;
    record("从像素识别 "+plan.controls.map(row=>row.code).join("、")+"，定位到 ("+plan.x+", "+plan.y+")。");
    state.textContent="等待点击";
    phase="click";
  }else if(phase==="click"){
    if(fault.value==="reorder"&&!swapped){
      layout.push(layout.shift());
      swapped=true;
      screen(layout);
    }
    if(phase!=="click" || $("#studio").hidden)return;
    if(observed.join("")!==observe().join("")){
      record("画面已变化，丢弃过期坐标并重新观察。");
      phase="locate";
      state.textContent="重新定位";
      return;
    }
    const box=canvas.getBoundingClientRect();
    phase="dispatch";
    canvas.dispatchEvent(new MouseEvent("click",{clientX:box.left+plan.x*box.width/120,clientY:box.top+plan.y*box.height/72}));
    if(!opened)return finish(false,"未命中有效控件。");
    record("已对实验画布发送一次坐标点击。");
    state.textContent="等待复核";
  }else if(phase==="verify"){
    const result=await api("/api/vision",{instruction:"核对 "+target,frame:observe(),reader:reader.value});
    if(result.action!=="done"||"RB-"+opened!==target)return finish(false,"详情为 RB-"+opened+"，与目标不符。");
    const note=sample("graph-rag").documents.find(row=>row.startsWith(target+" 建议 "));
    caption.textContent=note||target;
    finish(true,"重新读取详情页，确认已打开 "+target+"。");
  }
}
async function executeFlow(allSteps){
  if(busy)return;
  busy=true;
  enable();
  try{
    for(let i=0;i<8&&phase!=="ended"&&!$("#studio").hidden;i++){
      await advance();
      if(!allSteps||phase==="ended")break;
      await new Promise(resolve=>setTimeout(resolve,320));
    }
    if(allSteps&&phase!=="ended"&&!$("#studio").hidden)finish(false,"达到执行步数上限。");
  }catch(error){finish(false,error.message);}
  finally{busy=false;enable();}
}
reader.onchange=order.onchange=fault.onchange=reset.onclick=prepare;
step.onclick=()=>executeFlow(false);
go.onclick=()=>executeFlow(true);

const cases=[
  ["tool-grpo","GRPO 工具策略","工具成本","tool_cost",[.05,.2,.9],r=>[
    "留出集通过 "+r.before.passed+" → "+r.after.passed+" / "+r.total,
    "零方差组 "+r.zero_variance_groups+" / "+r.groups+"，裁剪比例 "+(r.clip_fraction*100).toFixed(2)+"%。"]],
  ["trajectory-reflection","反思与轨迹修复","修订轮数","revisions",[2,1,0,3],r=>[
    "原样重试 "+r.blind_retry.passed+" → 反馈修复 "+r.after.passed+" / "+r.total,
    "最终平均调用 "+r.after.avg_calls+" 次，包含重放与试删在内共 "+r.optimization_calls+" 次。"]],
  ["moe-routing","MoE 专家派发","平衡轮数","rounds",[4,0,1,8],r=>[
    "专家负载 "+r.before.loads.join("·")+" → "+r.after.loads.join("·"),
    "跨设备派发从 "+r.before.remote+" 到 "+r.after.remote+" 次，路由变化引起的输出差 "+r.output_delta.toFixed(4)+"。"]],
  ["flash-kernel","FlashAttention 分块","块长","block",[16,8,32,49],r=>[
    "单块最多 "+r.tile_scores+" 个分数",
    "共 "+r.dense_scores+" 个有效因果位置，跳过 "+r.skipped+" 个未来块，CPU 对照误差 "+r.max_error.toExponential(2)+"。"]],
  ["pd-split","预填充与解码分离","传输故障","fault",["none","corrupt","stale","exit"],r=>[
    r.sent_kv_bytes===null?"出现回退，传输量不计":("KV 载荷 "+r.full_kv_bytes+" → "+r.sent_kv_bytes+" 字节"),
    "复用 "+r.reused_tokens+" 个位置，回退 "+r.fallbacks+" 次，逐步对照"+(r.equivalent?"一致。":"存在差异。")]]
];
const batch=$("#labBatch"), runners=[];
const labels={none:"正常",corrupt:"损坏",stale:"错配",exit:"退出"};
for(const [id,title,field,key,values,describe] of cases){
  const card=el("section",undefined,"panel studioCase"),link=el("a",title+" ↗"),options=el("select");
  const label=el("label",field),measure=el("button","运行","outline"),body=el("div");
  link.href="#"+id;
  for(const value of values)options.add(new Option(labels[value]??String(value),String(value)));
  label.append(options);
  body.append(el("p","运行后查看指标，点击标题阅读源码。","storage"));
  card.append(link,label,measure,body);
  $("#labCases").append(card);
  async function run(){
    options.disabled=measure.disabled=true;
    body.replaceChildren(el("p","本机运行中…","storage"));
    try{
      const chosen=values[options.selectedIndex];
      const report=await api("/api/run",{id,args:{...sample(id),[key]:chosen}});
      if(report.passed===false)throw Error("默认断言失败，请核查课程。");
      const [main,details]=describe(report.output);
      const raw=el("details"),summary=el("summary","本次结果");
      raw.append(summary,el("pre",pretty(report.output)));
      body.replaceChildren(el("strong",main),el("p",details,"storage"),raw);
    }catch(error){body.replaceChildren(el("p",error.message,"warning"));}
    finally{options.disabled=measure.disabled=false;}
  }
  measure.onclick=options.onchange=()=>runCases([run]);
  runners.push(run);
}
async function runCases(selection){
  if(batch.disabled)return;
  batch.disabled=true;
  $("#labCases").inert=true;
  try{for(const run of selection)await run();}
  finally{$("#labCases").inert=false;batch.disabled=false;}
}
batch.onclick=()=>runCases(runners);
export function openStudio(){
  if(!initialized){initialized=true;prepare();}
}
