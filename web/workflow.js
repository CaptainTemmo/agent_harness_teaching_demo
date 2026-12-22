"use strict";

const fields=$("#wfUser"), search=$("#wfQuery"), status=$("#wfState"), alert=$("#wfError");
const decision=$("#wfDecision"), pending=$("#wfPending"), memories=$("#wfMemories");
const labels={idle:"待运行",pending:"等待审批",approved:"已批准",rejected:"已拒绝",
  insufficient:"证据不足",degraded:"已降级"};
let selected="", waiting=false, traces=[], traceGeneration=0;

function resetSample(){
  $("#wfLog").value=catalog.log;
  $("#wfTrace").value="ord-801";
  $("#wfFault").value="none";
  $("#wfDays").value=30;
}
resetSample();
$("#wfReset").onclick=resetSample;

function actionButton(label,handler,cls="outline"){
  const b=el("button",label,cls);
  b.type="button";
  b.onclick=handler;
  return b;
}
function render(data){
  selected=data.id;
  $("#wfEngine").textContent=data.engine==="LangGraph"?"LangGraph · SQLite":"Python 状态机 · SQLite";
  status.textContent=labels[data.status];
  $("#wfProfile").textContent=data.profile.total+" 条已批准"+(data.profile.top?" · 常见信号 "+data.profile.top:"");
  pending.replaceChildren();
  if(data.pending.length){
    pending.append(el("span","待审 "+data.pending.length));
    for(const row of data.pending){
      const b=actionButton(row.trace+" · "+row.id.slice(0,6),()=>command("status",{id:row.id}));
      b.classList.toggle("picked",row.id===selected);
      pending.append(b);
    }
  }
  const steps=$("#wfSteps");
  steps.replaceChildren();
  for(const step of data.steps) steps.append(el("span",step));
  decision.replaceChildren();
  if(data.status==="idle"){
    decision.append(el("p",data.pending.length?"选择一项待审任务，恢复审批。":"启动一次排查，查看 Supervisor 选择的路径。","storage"));
  }
  if(data.verdict) decision.append(el("p",data.verdict));
  if(data.evidence.length){
    const lines=el("pre",data.evidence.map(e=>"L"+e.line+"  "+e.text).join("\n"));
    decision.append(lines);
  }
  if(data.status==="pending"){
    const actions=el("div",undefined,"wfActions");
    for(const approve of [true,false]){
      actions.append(actionButton(approve?"批准写入":"拒绝写入",
        ()=>command("resume",{id:data.id,approve}),approve?"primary":"outline"));
    }
    actions.append(actionButton("删除待审任务",()=>forget(data.id),"quiet"));
    decision.append(el("h3",data.question),actions);
  }
  memories.replaceChildren();
  if(!data.memories.length) memories.append(el("p",search.value?"当前搜索没有匹配的摘要。":"批准后可在此检索或遗忘。","storage"));
  for(const row of data.memories){
    const item=el("div",undefined,"row");
    const body=el("div",row.summary);
    body.append(el("p","到期时间 "+new Date(row.expires).toLocaleString(),"storage"));
    item.append(body,actionButton("遗忘",()=>forget(row.id),"quiet"));
    memories.append(item);
  }
}
function forget(id){
  if(confirm("删除这项任务、检查点和对应的记忆？"))command("forget",{id});
}
async function command(action,extra={}){
  if(waiting)return;
  waiting=true;
  alert.textContent="";
  status.textContent="处理中…";
  const controls=all("#workflow :is(input,textarea,button,select)").filter(c=>!c.closest("#wfTelemetry"));
  controls.forEach(c=>c.disabled=true);
  try{
    const data=await api("/api/workflow",{action,user:fields.value.trim(),query:search.value.trim(),...extra});
    render(data);
  }catch(e){
    status.textContent="操作失败";
    alert.textContent=e.message;
  }finally{
    controls.forEach(c=>c.disabled=false);
    waiting=false;
    refreshTraces();
  }
}
fields.oninput=()=>{
  selected="";
  search.value="";
  for(const node of [pending,decision,memories,status,alert,$("#wfProfile"),$("#wfSteps")]) node.replaceChildren();
};
fields.onkeydown=e=>{if(e.key==="Enter")command("memory")};
$("#wfSearch").onsubmit=e=>{e.preventDefault();command(selected?"status":"memory",selected?{id:selected}:{})};
$("#wfStart").onclick=()=>{
  search.value="";
  command("start",{trace:$("#wfTrace").value.trim(),ttl_days:Number($("#wfDays").value),
    log:$("#wfLog").value,fault:$("#wfFault").value});
};

const picker=$("#wfTraces"), spans=$("#wfSpans");
function showTrace(){
  spans.replaceChildren();
  const trace=traces[picker.selectedIndex];
  if(!trace)return;
  const levels=new Map();
  for(const span of trace.spans){
    const row=el("div",undefined,"wfSpan"+(span.failed||span.attrs.degraded?" bad":""));
    const depth=span.parent?(levels.get(span.parent)||0)+1:0;
    levels.set(span.id,depth);
    const name=el("b",(depth?"↳ ":"")+span.name);
    name.style.paddingLeft=Math.min(depth,4)*10+"px";
    const track=el("div",undefined,"track"), bar=el("i");
    const total=Math.max(trace.elapsed,.001);
    bar.style.marginLeft=Math.min(99,100*span.offset/total)+"%";
    bar.style.width=Math.min(100,Math.max(.6,100*span.elapsed/total))+"%";
    track.append(bar);
    row.append(name,track,el("span",span.elapsed.toFixed(2)+" ms"));
    spans.append(row);
    const tags=Object.entries(span.attrs).map(([key,value])=>key+" = "+value);
    if(tags.length)spans.append(el("div",tags.join("   ·   "),"storage"));
  }
  spans.append(el("div","Trace ID  "+trace.id,"storage"));
}
async function refreshTraces(){
  const generation=++traceGeneration;
  try{
    const res=await fetch("/api/traces");
    if(!res.ok) throw Error();
    const data=await res.json();
    if(generation!==traceGeneration)return;
    traces=data.traces;
    $("#wfOtel").textContent=data.engine+" · Langfuse "+data.export;
    picker.replaceChildren(...traces.map(t=>new Option(t.name+" · "+t.elapsed+" ms · "+t.id.slice(0,6),t.id)));
    const useful=traces.findIndex(t=>!["memory","status"].includes(t.spans[0]?.attrs.action));
    if(useful>=0)picker.selectedIndex=useful;
    showTrace();
  }catch{
    $("#wfOtel").textContent="无法读取调用链";
  }
}
picker.onchange=showTrace;
$("#wfRefresh").onclick=refreshTraces;
export function openWorkflow(){
  if(selected)refreshTraces();
  else command("memory");
}
