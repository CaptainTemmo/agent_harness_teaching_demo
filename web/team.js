"use strict";

const roles=["侦查员","分析员","复核员"];
let files={}, activeFile="";
function renderOrder(){
  const container=$("#order");
  container.replaceChildren();
  pendingOrder.forEach((name,index)=>{
    const row=el("div",undefined,"row");
    row.append(el("span", (index===0?"首选":"备选 "+index)+"  "+name),el("div","","spacer"));
    for(const shift of [-1,1]){
      const destination=index+shift;
      const move=el("button",undefined,"small");
      move.type="button";
      move.setAttribute("aria-label",(shift===1?"下移 ":"上移 ")+name);
      move.disabled=destination<0||destination>=pendingOrder.length;
      move.append(icon(shift===1?"down":"up"));
      move.onclick=()=>{
        pendingOrder[index]=pendingOrder[destination];
        pendingOrder[destination]=name;
        renderOrder();
      };
      row.append(move);
    }
    container.append(row);
  });
}
function openSettings(){
  pendingOrder=[...order];
  $("#secret").value=key;
  $("#secret").type="password";
  renderOrder();
  $("#config").showModal();
}
function updateMode(){
  $("#mode").textContent=key?"智谱模式":"本地模式";
  $("#privacy").textContent=key?
    "在线协作将发送筛选后的日志片段，请先去除敏感信息。首选 "+order[0]+"。":
    "当前使用本地规则。设置智谱 API Key 后可由模型为各角色选择动作。";
}
$("#settings").onclick=$("#teamSettings").onclick=openSettings;
$("#close").onclick=()=>$("#config").close();
$("#config").onclose=()=>{$("#secret").value="";};
$("#eye").onclick=()=>{
  const input=$("#secret");
  input.type=input.type==="password"?"text":"password";
};
$("#clear").onclick=()=>{
  key="";
  $("#config").close();
  updateMode();
};
$("#configForm").onsubmit=event=>{
  event.preventDefault();
  key=$("#secret").value.trim();
  order=[...pendingOrder];
  $("#config").close();
  updateMode();
};
function showFile(name) {
  activeFile=name;
  $("#preview").textContent=files[name];
  $("#preview").scrollTop=0;
  all("#files button").forEach(button=>button.classList.toggle("active",button.textContent===name));
}
$("#save").onclick=()=>{
  const link=el("a");
  const url=URL.createObjectURL(new Blob([files[activeFile]],{type:"text/plain;charset=utf-8"}));
  link.download=activeFile.split("/").at(-1);
  link.href=url;
  link.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
};
function timeline(){
  const container=$("#roles");
  container.replaceChildren();
  roles.forEach((name,index)=>{
    if(index)container.append(icon("right"));
    const node=el("span",name);
    node.prepend(icon(["search","layers","shield"][index]));
    container.append(node);
  });
  $("#events").replaceChildren();
}
function addEvent(event){
  const entry=el("p");
  entry.append(el("b",event.role),el("span",event.message+(event.file?" → "+event.file:"")));
  $("#events").append(entry);
  $("#events").scrollTop=$("#events").scrollHeight;
  if(event.file && roles.includes(event.role)) all("#roles span")[roles.indexOf(event.role)].className="done";
}
const labels={
  running:"运行中",pausing:"等待安全点",paused:"已暂停",needs_key:"等待密钥",
  waiting_network:"等待网络",failed:"中断",unrecoverable:"文件损坏",completed:"已完成"
};
const activeStates=["running","pausing","waiting_network"];
let selectedId="", generation=0, timer, lastSnapshot="", busy=false;
let liveJob=null;

function updateLog(){
  $("#teamPrefill").hidden=true;
  const text=$("#logs").value;
  const lines=text?text.split("\n").length:0;
  $("#lineCount").textContent=lines.toLocaleString()+" 行 · "+(new Blob([text]).size/1024).toFixed(1)+" KiB";
}
function notice(message){
  $("#teamStatus").textContent=message;
  $("#teamStatus").className="fail";
}
async function api(path,data){
  const response=await fetch(path,data?{method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify(data)}:{});
  const result=await response.json();
  if(!response.ok)throw Error(result.error||"请求失败");
  return result;
}
function jobLabel(job){
  return new Date(job.created*1000).toLocaleString("zh-CN",{hour12:false})+
    " · "+job.id.slice(0,6)+" · "+(job.online?"智谱":"本地")+" · "+labels[job.status]+" "+job.stage+"/3";
}
async function historyList(restore=false){
  const session=generation;
  const rows=await api("/api/jobs");
  if(session!==generation)return;
  const select=$("#jobs");
  select.replaceChildren(new Option("新建诊断",""));
  for(const row of rows) select.add(new Option(jobLabel(row),row.id));
  select.value=selectedId;
  if(restore && rows.length){
    const latest=rows.find(row=>row.status!=="completed")||rows[0];
    await selectJob(latest.id);
  }
}
function updateControls(){
  const handoff=$("#a2aHandoff");
  if(handoff) handoff.disabled=busy;
  const state=liveJob?.status;
  const active=activeStates.includes(state);
  $("#pause").hidden=!active;
  $("#pause").disabled=busy||state==="pausing";
  $("#resume").hidden=!["paused","needs_key","failed"].includes(state);
  $("#resume").disabled=busy;
  $("#removeTask").hidden=!liveJob||active;
  $("#diagnose").disabled=busy||active;
  $("#diagnose").replaceChildren(icon("play"),liveJob?"用左侧日志启动新任务":"启动协作");
  $("#jobs").disabled=busy;
  $("#newTask").disabled=busy;
  $("#removeTask").disabled=busy;
  for(const field of ["#logs","#example","#upload","#simulate"]) $(field).disabled=busy||active;
}
function showJob(job){
  liveJob=job;
  updateControls();
  const status=$("#teamStatus");
  const mode={online:"智谱协作",offline:"本地规则",mixed:"已降级至规则"}[job.mode];
  status.textContent=job.status==="completed"?mode+" · 完成":labels[job.status];
  status.className=job.status==="completed"?"ok":["failed","unrecoverable"].includes(job.status)?"fail":"";
  const step=job.stage;
  const hints={
    unrecoverable:"缺少有效文件，请用原始日志新建任务",
    needs_key:"请重新设置 Key 并继续",pausing:"当前角色结束后暂停",paused:"进度已保存",
    waiting_network:"将在网络恢复后自动重试",completed:"报告已保存",running:"当前角色 · "+roles[step]
  };
  $("#checkpoint").textContent="检查点 "+step+"/3 · "+(hints[job.status]||"可重试");
  const option=Array.from($("#jobs").options).find(item=>item.value===job.id);
  if(option) option.textContent=jobLabel(job);
  const signature=JSON.stringify([job.id,step,job.events]);
  if(signature===lastSnapshot)return;
  lastSnapshot=signature;
  timeline();
  for(const event of job.events) addEvent(event);
  all("#roles span").forEach((element,index)=>element.classList.toggle("done",index<step));
  files=job.files;
  const names=Object.keys(files);
  $("#teamArtifacts").hidden=!names.length;
  $("#files").replaceChildren();
  for(const name of names){
    const button=el("button",name);
    button.onclick=()=>showFile(name);
    $("#files").append(button);
  }
  if(names.length)showFile(names.at(-1));
}
function schedule(session){
  clearTimeout(timer);
  timer=setTimeout(()=>poll(session),550);
}
async function poll(session){
  if(session!==generation||!selectedId)return;
  try{
    const job=await api("/api/job",{id:selectedId,action:"status"});
    if(session!==generation)return;
    showJob(job);
    if(activeStates.includes(job.status))schedule(session);
  }catch(error){
    if(session!==generation)return;
    if(error instanceof TypeError){
      notice("本机服务断开，自动重连中");
      timer=setTimeout(()=>poll(session),2000);
    }else notice(error.message);
  }
}
async function selectJob(id){
  clearTimeout(timer);
  selectedId=id;
  generation++;
  liveJob=null;
  lastSnapshot="";
  $("#jobs").value=id;
  $("#teamStatus").textContent=id?"正在读取":"待运行";
  $("#teamStatus").className="";
  $("#checkpoint").textContent="尚未创建检查点";
  $("#teamArtifacts").hidden=true;
  files={};
  activeFile="";
  $("#files").replaceChildren();
  $("#preview").textContent="";
  timeline();
  updateControls();
  if(id)await poll(generation);
}
function prefillTeam(evidence){
  if(busy || !evidence.length) return;
  // Preserve gaps so the three roles can cite the original log line numbers.
  const rows=[];
  for(const {line,text} of evidence) rows[line-1]=text;
  const next=rows.join("\n");
  const logs=$("#logs");
  if(logs.value && logs.value!==catalog.log && logs.value!==next &&
     !confirm("多智能体实战中已有自定义日志。要用已核对的 A2A 证据替换这份输入吗？已保存的任务不受影响。")) return;
  selectJob("");
  $("#simulate").checked=false;
  logs.value=next;
  updateLog();
  $("#teamPrefill").textContent="已预填 "+evidence.length+" 行 A2A 证据，空行用于保留原始行号。请先检查内容和模型设置，再手动启动协作。";
  $("#teamPrefill").hidden=false;
  window.addEventListener("hashchange",()=>{
    if(location.hash!=="#team") return;
    logs.scrollTop=Math.max(0,evidence[0].line-3)*parseFloat(getComputedStyle(logs).lineHeight);
    $("#teamPrefill").scrollIntoView({block:"nearest"});
  },{once:true});
  location.hash="#team";
}
async function command(action){
  if(busy)return;
  if(action==="resume" && liveJob.online && !key){
    openSettings();
    return;
  }
  if(action==="delete" && !confirm("删除该任务的本地日志、检查点和交接文件？"))return;
  if(action==="new"){
    $("#teamStatus").className="";
    $("#teamStatus").textContent="正在创建…";
    $("#teamArtifacts").hidden=true;
    timeline();
    lastSnapshot="";
  }
  busy=true;
  clearTimeout(timer);
  generation++;
  updateControls();
  try{
    const job=action==="new"?
      await api("/api/team",{log:$("#logs").value,key,models:order,simulate:$("#simulate").checked}):
      await api("/api/job",{id:selectedId,action,key:action==="resume"?key:""});
    if(job.deleted) await selectJob("");
    else{
      selectedId=job.id;
      showJob(job);
      if(activeStates.includes(job.status))schedule(generation);
    }
    await historyList();
  }catch(error){
    notice(error.message);
    if(activeStates.includes(liveJob?.status))schedule(generation);
  }finally{
    busy=false;
    updateControls();
  }
}
$("#logs").oninput=updateLog;
$("#example").onclick=()=>{
  $("#logs").value=catalog.log;
  updateLog();
};
$("#upload").onchange=async event=>{
  const file=event.target.files[0];
  if(!file) return;
  event.target.value="";
  if(file.size>12*1024*1024){notice("文件最大为 12 MiB");return;}
  const session=generation;
  const content=await file.text();
  if(session!==generation) return;
  $("#logs").value=content;
  updateLog();
};
$("#jobs").onchange=event=>selectJob(event.target.value);
$("#newTask").onclick=()=>selectJob("");
$("#removeTask").onclick=()=>command("delete");
$("#resume").onclick=()=>command("resume");
$("#pause").onclick=()=>command("pause");
$("#diagnose").onclick=()=>command("new");
async function start(){
  const response=await fetch("/api/catalog");
  if(!response.ok) throw Error("无法获取课程列表");
  catalog=await response.json();
  order=[...catalog.models];
  $("#logs").value=catalog.log;
  updateLog();
  updateMode();
  if(catalog.groups.advanced){
    studioLab=await import("/studio.js");
    $("#studioNav").hidden=false;
    for(const link of all(".studioLink"))link.hidden=false;
  }
  if(catalog.groups.frontier){
    perfLab=await import("/frontier.js");
    $("#perfNav").hidden=false;
    for(const link of all(".perfLink"))link.hidden=false;
  }
  if(catalog.groups.workflow){
    flowLab=await import("/workflow.js");
    $("#flowNav").hidden=false;
    for(const link of all(".proLink")) link.hidden=false;
  }
  if(catalog.groups.a2a){
    const lab=await import("/a2a.js");
    lab.resetA2A();
  }else{
    $("#a2aNav").hidden=true;
    $("#oldServer").hidden=false;
  }
  timeline();
  $("#loading").hidden=true;
  window.addEventListener("hashchange",route);
  route();
  try {await historyList(true);} catch(error){notice(error.message);}
}
start().catch(error=>{
  $("#loading").hidden=false;
  $("#loading").textContent="课程加载失败，请刷新或重启本地服务。"+error.message;
});
