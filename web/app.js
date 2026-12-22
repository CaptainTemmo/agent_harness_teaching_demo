"use strict";

const $ = selector => document.querySelector(selector);
const all = selector => [...document.querySelectorAll(selector)];
const pretty = value => JSON.stringify(value, null, 2);
const paths = {
  menu:"M4 6h16M4 12h16M4 18h16",
  book:"M12 6Q8 3 2 5v15q5-2 10 0 5-2 10 0V5q-6-2-10 1v14",
  network:"M9 3h6v6H9zM3 16h6v5H3zM15 16h6v5h-6zM12 9v4m-6 3v-3h12v3",
  parallel:"M3 12h3c3 0 1-7 5-7h6m-3-3 3 3-3 3M6 12c3 0 1 7 5 7h6m-3-3 3 3-3 3M3 10v4M21 5v14",
  tune:"M3 7h5m4 0h9M3 17h9m4 0h5M8 4h4v6H8zM12 14h4v6h-4z",
  search:"M18 10a7.5 7.5 0 1 1-15 0 7.5 7.5 0 0 1 15 0M16 16l5.5 5.5",
  left:"M15 6l-6 6 6 6",right:"M9 6l6 6-6 6",up:"M6 15l6-6 6 6",down:"M6 9l6 6 6-6",
  layers:"M2 7l10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5",
  code:"M7 6l-6 6 6 6M17 6l6 6-6 6M14 3l-4 18",
  chat:"M4 4h16q2 0 2 2v10q0 2-2 2H9l-6 4V6q0-2 1-2zM8 9h9M8 13h6",
  expand:"M9 4H4v5m11-5h5v5M4 15v5h5m11-5v5h-5",
  copy:"M9 8h10q2 0 2 2v9q0 2-2 2H9q-2 0-2-2v-9q0-2 2-2zM16 5V3H3v13h1",
  flask:"M8 3h8M10 3v7L4 19q-1 2 2 2h12q3 0 2-2l-6-9V3M8 14h8",
  reset:"M3 10a9 9 0 1 1 2 8M3 4v6h6",
  play:"M6 3l14 9-14 9z",terminal:"M4 4h16q2 0 2 2v12q0 2-2 2H4q-2 0-2-2V6q0-2 2-2zM6 9l3 3-3 3m6 0h5",
  file:"M5 2h9l5 5v15H5zM14 2v6h5M9 12h6m-6 4h6",
  upload:"M12 16V3m-5 5 5-5 5 5M3 15v6h18v-6",
  download:"M12 3v13m-5-5 5 5 5-5M3 16v5h18v-5",
  eye:"M2 12q10-16 20 0-10 16-20 0M15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0",
  x:"M6 6l12 12M6 18 18 6",check:"M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M8 12l3 3 5-6",
  chip:"M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3M19 9h3m-3 6h3",
  shield:"M12 2l8 4v6q0 6-8 10-8-4-8-10V6zM8 12l3 3 5-6",
  db:"M3 6c0-5 18-5 18 0s-18 5-18 0v12c0 5 18 5 18 0V6M3 12c0 5 18 5 18 0",
};
function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const path = document.createElementNS(svg.namespaceURI, "path");
  path.setAttribute("d", paths[name]);
  for (const [key, value] of Object.entries({viewBox:"0 0 24 24", fill:"none", stroke:"currentColor",
      "stroke-width":"1.8", "stroke-linecap":"round", "stroke-linejoin":"round","aria-hidden":"true"})) {
    svg.setAttribute(key, value);
  }
  svg.append(path);
  return svg;
}
function el(tag, text, cls="") {
  const item = document.createElement(tag);
  item.className = cls;
  if (text !== undefined) item.textContent = text;
  return item;
}
all("[data-icon]").forEach(item => item.prepend(icon(item.dataset.icon)));

function drawDiagram(canvas, variant) {
  const ctx = canvas.getContext("2d");
  ctx.setTransform(2, 0, 0, 2, 0, 0);
  ctx.clearRect(0,0,414,240);
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  function path(points, stroke, width, fill) {
    ctx.beginPath();
    for (const [x,y] of points) ctx.lineTo(x,y);
    if (fill) { ctx.closePath(); ctx.fillStyle=fill; ctx.fill(); }
    if (stroke) { ctx.lineWidth=width; ctx.strokeStyle=stroke; ctx.stroke(); }
  }
  function dot(x,y,r,color) {
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(x,y,r,0,Math.PI*2);
    ctx.fill();
  }
  for(let i=-9;i<17;i++) {
    for(let j=0;j<16;j++){
      const x=i*25+j*12, y=j*16;
      if(x>0) dot(x,y,1,"rgba(116,128,219,"+Math.min(.27,x/680)+")");
    }
  }
  const routes = [
    [[0,155],[65,120],[112,144],[163,117]], [[86,51],[125,73],[160,54],[194,73]],
    [[145,162],[87,194],[116,210]], [[249,166],[296,193],[355,160],[418,194]],
    [[264,84],[329,46],[366,66],[415,40]], [[275,127],[335,93],[382,118],[420,96]]
  ];
  for(const route of routes) {
    ctx.setLineDash([4,5]);
    path(route,"#9ca5f7",1.4);
    ctx.setLineDash([]);
    const [x,y] = route[1];
    dot(x,y,6,"#cdd4ff"); dot(x,y,4.5,"white"); dot(x,y,2.9,"#8187ff");
  }
  function tile(x,y,r,h,top,left,right,edge) {
    const d=r*.53;
    const points=[[x-r,y],[x,y+d],[x+r,y],[x,y-d]];
    path([points[0],points[1],[x,y+d+h],[x-r,y+h]],left,2,left);
    path([points[1],points[2],[x+r,y+h],[x,y+d+h]],right,2,right);
    path(points,edge,1.6,top);
  }
  const gradient=ctx.createLinearGradient(120,40,290,127);
  gradient.addColorStop(0,"#a5aeff"); gradient.addColorStop(.48,"#7574fb"); gradient.addColorStop(1,"#4846d9");
  ctx.shadowColor="#555de746";ctx.shadowBlur=30;ctx.shadowOffsetY=19;
  tile(213,151,91,9,"#b9c8ff","#a4affc","#8491f3","#aab7ff");
  ctx.shadowBlur=0;ctx.shadowOffsetY=0;
  tile(213,126,91,9,"#f7faff","#e1e5ff","#c5cdfc","#a9b4fe");
  tile(213,99,91,10,"#b3baff","#969af8","#767ee9","#9b9cff");
  tile(213,72,91,12,gradient,"#6465ed","#4241c9","#7d83ff");
  ctx.save();
  ctx.transform(1,.53,-1,.53,213,72);
  if(variant==="team") {
    path([[-16,-13],[0,-13],[0,13],[16,13]],"white",3);
    for(const [x,y] of [[-16,-13],[16,13],[0,0]])dot(x,y,5,"white");
  } else {
    path([[-13,-10],[-24,0],[-13,10]],"white",4.5);
    path([[13,-10],[24,0],[13,10]],"white",4.5);
    path([[4,-15],[-4,15]],"white",4);
  }
  ctx.restore();
  for(const [x,y,size] of [[88,76,15],[340,128,17],[280,39,8],[113,175,9]]) {
    tile(x,y,size,size,"#f8faff","#c5cfff","#9aa8f6","#aab3fa");
  }
  for(const [x,y] of [[130,101],[318,170],[357,57],[161,201]]) {
    path([[x-4,y],[x+4,y]],"#9097f8",1.8);
    path([[x,y-4],[x,y+4]],"#9097f8",1.8);
  }
}
drawDiagram($("#diagram"),"lesson");
drawDiagram($("#teamDiagram"),"team");

let catalog, current, view="source", key="", order=[], pendingOrder=[];
let drafts={}, results={}, running=new Set(), openGroups=new Set(["context"]);
let completed=new Set();
try {completed = new Set(JSON.parse(localStorage.getItem("harness-complete") || "[]"));} catch {}
const groupIcons={context:"layers",agent:"chip",rag:"db",ops:"shield",recovery:"reset",algorithm:"network",a2a:"parallel",
  workflow:"layers",neural:"flask",platform:"terminal",frontier:"chip",advanced:"flask"};
let flowLab, perfLab, studioLab;
const shortNames={"chunking":"日志事件分块","drain3":"Drain3 日志模板","bm25":"BM25 检索",
  cosine:"余弦相似度","hybrid-search":"混合检索与 RRF",reranker:"重排模型", "agentic-rag":"Agentic RAG",
  "retrieval-eval":"检索评测","hierarchical-summary":"分层摘要","map-reduce":"Map-Reduce 摘要",
  mcp:"MCP 工具协议",lora:"LoRA 低秩微调","top-p":"Top-p 核采样",harness:"Agent Harness"};
function sidebar() {
  const count=catalog.lessons.filter(item=>completed.has(item.id)).length;
  $("#progress").replaceChildren(el("b",count), " / "+catalog.lessons.length);
  $("#bar").style.width=(100*count/catalog.lessons.length)+"%";
  const list=$("#chapters");
  list.replaceChildren();
  const query=$("#search").value.trim().toLowerCase();
  for (const [group,name] of Object.entries(catalog.groups)) {
    const items=catalog.lessons.filter(item=>item.group===group &&
      [item.title,item.english,item.id,item.function,name,shortNames[item.id]].join(" ").toLowerCase().includes(query));
    if(!items.length) continue;
    const expanded=Boolean(query)||openGroups.has(group);
    const button=el("button",undefined,"chapter"+(expanded?" open":""));
    button.setAttribute("aria-expanded",expanded);
    button.append(icon(groupIcons[group]),name,el("span",items.length),icon("right"));
    button.onclick=()=>{
      if(query) $("#search").value="";
      if(expanded) openGroups.delete(group); else openGroups.add(group);
      sidebar();
    };
    list.append(button);
    if(expanded) for(const item of items) {
      const link=el("a",shortNames[item.id]||item.title,"lesson");
      link.href="#"+item.id;
      link.title=item.english;
      link.onclick=()=>menu(false);
      if(current===item && !$("#course").hidden) link.classList.add("active");
      if(completed.has(item.id)) {
        link.classList.add("done");
        link.prepend(icon("check"));
      }
      list.append(link);
    }
  }
  if(!list.childElementCount) list.append(el("p","未找到课程，试试 RAG 或 MCP","quiet"));
}
function menu(open){
  document.body.classList.toggle("showMenu",open);
  $("#scrim").hidden=!open;
}
$("#menu").onclick=()=>menu(!document.body.classList.contains("showMenu"));
$("#scrim").onclick=()=>menu(false);
$("#search").oninput=sidebar;
document.addEventListener("keydown",event=>{
  if(event.key==="Escape") menu(false);
  if(event.key==="/" && !event.ctrlKey && !event.altKey &&
     !event.target.matches("input,textarea,select") && !$("dialog[open]")){
    event.preventDefault();
    if(matchMedia("(max-width:1040px)").matches) menu(true);
    $("#search").focus();
  }
});
function highlight(source) {
  const tokens=/(#.*|(?:f|r)?(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|\b(?:def|from|import|while|continue|break|else|elif|True|False|None|as|class|for|in|if|return|not|or|and|with|raise|is|lambda|try|finally|except|yield)\b|\b\d+(?:\.\d+)?\b|\b[a-zA-Z_]\w*(?=\())/g;
  return source.split("\n").map((line,index)=>{
    const row=el("span",undefined,"line");
    row.dataset.n=index+1;
    line.split(tokens).forEach((token,i)=>{
      if(i%2===0) row.append(token);
      else {
        let kind="kw";
        if(token.startsWith("#")) kind="comment";
        else if(/['"]/.test(token)) kind="str";
        else if(/^\d/.test(token)) kind="num";
        else if(line.includes(token+"(")) kind="fn";
        row.append(el("span",token,kind));
      }
    });
    return row;
  });
}
function paragraphs(text) {
  const sentences=text.match(/[^。！？]+[。！？]?/g)||[text];
  const nodes=[];
  for(const sentence of sentences){
    const p=el("p");
    sentence.split(/(\b[A-Za-z_]\w*\b)/g).forEach((part,index)=>{
      p.append(index%2 && current.code.includes(part) ? el("code",part) : part);
    });
    nodes.push(p);
  }
  return nodes;
}
function showView(name) {
  view=name;
  for(const button of all("[data-view]")){
    const active=button.dataset.view===name;
    button.classList.toggle("selected",active);
    button.setAttribute("aria-pressed",active);
    $("#"+button.dataset.view).hidden=!active;
  }
}
all("[data-view]").forEach(button=>button.onclick=()=>showView(button.dataset.view));
function route(){
  const id=location.hash.slice(1);
  const team=id==="team", a2a=id==="a2a" && Boolean(catalog.groups.a2a);
  const flow=id==="workflow" && Boolean(flowLab);
  const perf=id==="frontier" && Boolean(perfLab);
  const studio=id==="studio" && Boolean(studioLab);
  $("#studio").hidden=!studio;
  $("#studioNav").classList.toggle("active",studio);
  $("#frontier").hidden=!perf;
  $("#perfNav").classList.toggle("active",perf);
  $("#workflow").hidden=!flow;
  $("#flowNav").classList.toggle("active",flow);
  $("#team").hidden=!team;
  $("#a2a").hidden=!a2a;
  $("#course").hidden=team||a2a||flow||perf||studio;
  $("#teamNav").classList.toggle("active",team);
  $("#a2aNav").classList.toggle("active",a2a);
  $("#learnNav").classList.toggle("active",!team&&!a2a&&!flow&&!perf&&!studio);
  window.scrollTo({top:0,behavior:"instant"});
  menu(false);
  if(studio){
    openGroups.add("advanced");
    sidebar();
    document.title="综合实战 · Harness Lab";
    studioLab.openStudio();
    return;
  }
  if(perf){
    openGroups.add("frontier");
    sidebar();
    document.title="性能与精度对照 · Harness Lab";
    perfLab.openBench();
    return;
  }
  if(flow){
    openGroups.add("workflow");
    sidebar();
    document.title="工作流与记忆 · Harness Lab";
    flowLab.openWorkflow();
    return;
  }
  if(team) {sidebar();document.title="日志故障诊断 · Harness Lab";return;}
  if(a2a) {
    openGroups.add("a2a");
    sidebar();
    document.title="A2A 并行排查 · Harness Lab";
    return;
  }
  current=catalog.lessons.find(item=>item.id===id)||catalog.lessons[0];
  $("#advanced").hidden=current!==catalog.lessons[0]||!catalog.groups.a2a;
  $("#practiceLink").hidden=current.group!=="a2a";
  $("#proTools").hidden=!["workflow","neural","platform","frontier","advanced"].includes(current.group);
  $("#backendToggle").hidden=current.group!=="neural";
  $("#backendHint").textContent=current.id==="neural-retrieval"?"PyTorch 首次训练并建库，之后复用模型和索引。":
    current.group==="neural"?"默认运行 Python 对照组。切换后将用 CPU 训练，首次加载可能较慢。":"";
  $("#learnNav").href="#"+current.id;
  openGroups.add(current.group);
  if($("#search").value && !$(".lesson[href='#"+current.id+"']")) $("#search").value="";
  sidebar();
  const active=$(".lesson.active");
  const aside=$("aside");
  if(active && aside.clientHeight){
    if(active.offsetTop<aside.scrollTop) aside.scrollTop=Math.max(0,active.offsetTop-60);
    if(active.offsetTop+active.offsetHeight>aside.scrollTop+aside.clientHeight)
      aside.scrollTop=active.offsetTop-aside.clientHeight+active.offsetHeight+15;
  }
  const index=catalog.lessons.indexOf(current);
  $("#previous").disabled=index===0;
  $("#next").disabled=index===catalog.lessons.length-1;
  $("#index").textContent=(index+1)+" / "+catalog.lessons.length;
  const group=el("span",catalog.groups[current.group]);
  group.prepend(icon(groupIcons[current.group]));
  $("#trail").replaceChildren(el("span","课程实验室"),icon("right"),group,icon("right"),el("b","第 "+(index+1)+" 课"));
  $("#english").textContent=current.english;
  $("#title").textContent=current.title;
  document.title=current.title+" · Harness Lab";
  $("#concept").textContent=current.concept;
  $("#file").textContent=current.file;
  $("#code").replaceChildren(...highlight(current.code));
  $("#code").scrollTo(0,0);
  $("#guide").replaceChildren(el("h3",current.function+"()"),...paragraphs(current.guide));
  $("#interview").replaceChildren(el("div",current.question,"question"),el("h3","参考回答"),...paragraphs(current.answer));
  $("#assertion").textContent=current.assertion;
  $("#args").value=drafts[current.id]??pretty(current.sample);
  showView("source");
  displayResult();
}
function turn(step) {
  const next=catalog.lessons[catalog.lessons.indexOf(current)+step];
  if(next) location.hash=next.id;
}
$("#previous").onclick=()=>turn(-1);
$("#next").onclick=()=>turn(1);
$("#expand").onclick=()=>{
  $("#readerTitle").textContent=current.title+" · "+$(".tabs .selected").textContent;
  const content=$(view==="source"?"#code":"#"+view).cloneNode(true);
  content.removeAttribute("id");
  if(view==="source") content.className="sourceCopy";
  $("#fullText").replaceChildren(content);
  $("#reader").showModal();
};
$("#readerClose").onclick=()=>$("#reader").close();
$("#copy").onclick=async()=>{
  const button=$("#copy");
  try {
    await navigator.clipboard.writeText(current.code);
    button.replaceChildren(icon("check"),"已复制");
  } catch {
    button.textContent="请手动复制";
  }
  setTimeout(()=>button.replaceChildren(icon("copy"),"复制"),1500);
};
function displayResult(){
  const result=results[current.id];
  const busy=running.has(current.id);
  $("#backendToggle").disabled=busy;
  if(current.group==="neural"){
    try{
      const args=JSON.parse($("#args").value);
      if(!args || typeof args!=="object" || Array.isArray(args)) throw Error();
      $("#backendToggle").textContent=args.backend==="torch"?"切换到 Python":"切换到 PyTorch";
    }catch{$("#backendToggle").disabled=true;}
  }
  $("#run").disabled=busy;
  $("#args").disabled=busy;
  $("#reset").disabled=busy;
  const status=$("#status"), output=$("#output");
  status.textContent="";
  status.className="";
  if(!result||busy){
    output.className="empty";
    output.replaceChildren(icon("terminal"),busy?"正在执行 Python 函数…":"运行测试后，在这里查看结果");
    return;
  }
  output.className=result.error?"fail":"";
  output.textContent=result.error||pretty(result.output);
  output.scrollTop=0;
  status.className=result.error||result.passed===false?"fail":"ok";
  const state=result.default ? (result.passed?"测试通过":"断言失败") : "自定义用例已执行";
  status.textContent=result.error?"执行失败":state+" · "+result.elapsed+" ms";
}
$("#args").oninput=()=>{
  drafts[current.id]=$("#args").value;
  delete results[current.id];
  displayResult();
};
$("#reset").onclick=()=>{
  $("#args").value=pretty(current.sample);
  $("#args").oninput();
};
$("#backendToggle").onclick=()=>{
  const args=JSON.parse($("#args").value);
  args.backend=args.backend==="torch"?"python":"torch";
  $("#args").value=pretty(args);
  $("#args").oninput();
};
function markComplete(id){
  completed.add(id);
  try {localStorage.setItem("harness-complete",pretty([...completed]));} catch {}
  sidebar();
}
$("#run").onclick=async()=>{
  const id=current.id;
  running.add(id);
  displayResult();
  try {
    let args;
    try {args=JSON.parse($("#args").value);}
    catch {throw Error("JSON 格式有误，请检查引号、逗号和括号。");}
    const response=await fetch("/api/run",{method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({id,args})});
    const result=await response.json();
    results[id]=result;
    if(result.passed===true) markComplete(id);
  } catch(error){results[id]={error:error.message};}
  finally{
    running.delete(id);
    if(current.id===id) {
      displayResult();
      if(!$("#course").hidden && $("#output").getBoundingClientRect().top>innerHeight-95)
        $("#output").scrollIntoView({block:"center",behavior:"smooth"});
    }
  }
};
