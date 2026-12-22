"use strict";

const a2aLog=$("#a2aLog"), a2aTrace=$("#a2aTrace"), a2aFault=$("#a2aFault");
const a2aState=$("#a2aState"), a2aTraceView=$("#a2aTraceView"), a2aVerdict=$("#a2aVerdict");
const a2aMessages=$("#a2aMessages");

function clearA2A(){
  const log=a2aLog.value;
  const lines=log?log.replace(/\n$/,"").split("\n").length:0;
  const bytes=new Blob([log]).size;
  $("#a2aSize").textContent=lines+" 行 · "+bytes+" / 8192 B";
  $("#a2aSize").classList.toggle("fail",lines>80||bytes>8192);
  a2aState.className="";
  a2aState.textContent="待运行";
  $("#a2aGuide").hidden=false;
  a2aTraceView.hidden=a2aVerdict.hidden=$("#a2aWire").hidden=true;
  for(const node of [a2aTraceView,a2aVerdict,a2aMessages,$("#a2aContext")]) node.replaceChildren();
}
export function resetA2A(){
  a2aLog.value=catalog.log;
  a2aTrace.value="ord-801";
  a2aFault.value="none";
  clearA2A();
}
for(const input of [a2aLog,a2aTrace,a2aFault]) input.oninput=clearA2A;
$("#a2aReset").onclick=resetA2A;

function showBranch(branch,total,matched){
  const {name,skill,startMs,endMs,error,data}=branch;
  const row=el("div",undefined,"a2aBranch "+skill);
  const header=el("div",undefined,"row");
  const label=el("h3",name);
  label.prepend(icon(skill==="signals"?"search":"terminal"));
  header.append(label,el("span",startMs+" – "+endMs+" ms"));
  const track=el("div",undefined,"track");
  const interval=el("i");
  interval.style.marginLeft=(100*startMs/total)+"%";
  interval.style.width=(100*(endMs-startMs)/total)+"%";
  track.append(interval);
  row.append(header,track);
  if(error){
    row.classList.add("failed");
    row.append(el("p",error,"fail"));
  }else{
    const hits=skill==="signals"?data.hits:data.lines.map(line=>({line}));
    const tags=el("div",undefined,"a2aTags");
    for(const {line,kind} of hits){
      const text="L"+line+(kind?" "+kind:"");
      tags.append(el("span",text,matched.has(line)?"matched":""));
    }
    if(!hits.length) tags.append(skill==="signals"?"没有识别到异常":"没有匹配的请求");
    row.append(tags);
  }
  a2aTraceView.append(row);
}

function showWire({name,wire}){
  const group=el("section");
  group.append(el("h3",name));
  for(const frame of wire){
    const item=el("details");
    const method=frame.request?.method||"Agent Card";
    const summary=el("summary",frame.method+"  "+method);
    if(frame.response?.error) summary.append(el("span"," · "+frame.response.error.code,"fail"));
    item.append(summary,el("pre",pretty(frame)));
    group.append(item);
  }
  a2aMessages.append(group);
}

function showA2A({output,elapsed,passed}){
  const {branches,evidence,contextId,status,verdict}=output;
  const state={verified:"已核对",insufficient:"证据不足",degraded:"已降级"}[status];
  a2aState.className=passed===false?"fail":status;
  a2aState.textContent=(passed===false?"断言失败":state)+" · "+elapsed+" ms";
  const total=Math.max(...branches.map(b=>b.endMs),0.001);
  const matched=new Set(evidence.map(e=>e.line));
  $("#a2aGuide").hidden=true;
  a2aTraceView.hidden=a2aVerdict.hidden=$("#a2aWire").hidden=false;
  a2aTraceView.append(el("p","时间条共用同一起点，显示各分支的起止时间。","storage"));
  for(const branch of branches){
    showBranch(branch,total,matched);
    showWire(branch);
  }
  a2aVerdict.className=status;
  a2aVerdict.append(el("h3","证据复核 · "+state),el("p",verdict));
  if(evidence.length){
    const lines=el("div",undefined,"a2aLines");
    for(const {line,text} of evidence){
      const entry=el("div");
      entry.append(el("b","L"+line),el("span",text));
      lines.append(entry);
    }
    a2aVerdict.append(lines);
    if(status==="verified"){
      const handoff=el("button","交给三角色复核","outline");
      handoff.id="a2aHandoff";
      handoff.disabled=busy;
      handoff.onclick=()=>prefillTeam(evidence);
      a2aVerdict.append(handoff,el("p","仅预填已核对的脱敏证据，保留原始行号。跳转后需手动启动协作。","storage"));
    }
  }
  $("#a2aContext").textContent="contextId · "+contextId;
}

$("#a2aRun").onclick=async()=>{
  const id="a2a-parallel";
  const args={log:a2aLog.value,trace:a2aTrace.value.trim(),fault:a2aFault.value};
  const fields=[a2aLog,a2aTrace,a2aFault,$("#a2aReset"),$("#a2aRun")];
  clearA2A();
  for(const field of fields) field.disabled=true;
  a2aState.textContent="正在请求两个 Agent…";
  try{
    const result=await api("/api/run",{id,args});
    showA2A(result);
    if(result.passed===true) markComplete(id);
  }catch(error){
    clearA2A();
    a2aState.className="fail";
    a2aState.textContent="运行失败";
    a2aTraceView.hidden=false;
    a2aTraceView.append(el("p",error.message,"fail"));
    $("#a2aGuide").hidden=true;
  }finally{
    for(const field of fields) field.disabled=false;
    if(!$("#a2a").hidden && $("#a2aResult").getBoundingClientRect().top>innerHeight-100)
      $("#a2aResult").scrollIntoView({block:"start"});
  }
};
