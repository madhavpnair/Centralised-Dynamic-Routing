(function(){
"use strict";
var svg=document.getElementById("network"), shell=document.getElementById("map-shell");
var menu=document.getElementById("road-menu"), tip=document.getElementById("tooltip");
var input=document.getElementById("vehicle-count"), activeRoad=null, data=null, view=[0,0,1100,720], fitKey="", busy=false, drag=null, selected="";
var NS="http://www.w3.org/2000/svg";
function post(type,extra){window.parent.postMessage(Object.assign({isStreamlitMessage:true,type:type},extra||{}),"*");}
function height(){post("streamlit:setFrameHeight",{height:shell.getBoundingClientRect().height+2});}
function el(name,attrs,parent){var n=document.createElementNS(NS,name);Object.keys(attrs||{}).forEach(function(k){n.setAttribute(k,String(attrs[k]));});if(parent)parent.appendChild(n);return n;}
function points(a){return a.map(function(p){return p[0]+","+p[1];}).join(" ");}
function setView(v){view=v;svg.setAttribute("viewBox",v.join(" "));}
function color(c){return c<35?"#159b8b":c<70?"#d9a437":"#df6268";}
function closeMenu(){menu.hidden=true;activeRoad=null;tip.hidden=true;}
function updateCount(){
 var n=Number(input.value),valid=Number.isInteger(n)&&n>=1&&n<=1000;
 document.getElementById("add-vehicles").disabled=busy||!valid;
 document.getElementById("remove-vehicles").disabled=busy||!valid||!activeRoad||n>activeRoad.count;
 document.getElementById("clear-vehicles").disabled=busy||!activeRoad||activeRoad.count===0;
 document.getElementById("impact").textContent=valid?"Adds "+(n*5)+" volume · "+(n*2)+" occupancy · "+(n*3.2).toFixed(1)+" congestion points":"Enter a whole number from 1 to 1000.";
}
function selectRoad(id){selected=id;svg.querySelectorAll(".road-badge").forEach(function(b){b.classList.toggle("active",b.dataset.roadId===id);});}
function popup(road,x,y){
 activeRoad=road;selectRoad(road.id);tip.hidden=true;busy=false;
 document.getElementById("menu-title").textContent="Road "+road.id;
 document.getElementById("road-detail").textContent=road.count+" active vehicle(s) · congestion "+road.congestion.toFixed(1);
 input.value="1";menu.hidden=false;updateCount();
 var rect=shell.getBoundingClientRect();
 menu.style.left=Math.max(10,Math.min(x-rect.left+10,rect.width-menu.offsetWidth-12))+"px";
 menu.style.top=Math.max(48,Math.min(y-rect.top+6,rect.height-menu.offsetHeight-14))+"px";
 input.focus();input.select();
}
function action(kind){
 if(!activeRoad||busy)return;
 var n=Number(input.value);
 if(kind!=="clear"&&(!Number.isInteger(n)||n<1||n>1000))return;
 busy=true;updateCount();
 var road=activeRoad;
 post("streamlit:setComponentValue",{value:{
  event_id:(window.crypto&&crypto.randomUUID)?crypto.randomUUID():String(Date.now())+"-"+Math.random(),
  session_token:data.session_token,action:kind,road_id:road.id,count:n
 },dataType:"json"});
 menu.hidden=true;tip.hidden=true;
}
function render(next){
 if(data&&data.session_token!==next.session_token){closeMenu();selected="";}
 data=next;busy=false;
 var newFit=String(data.fit_revision)+"-"+data.session_token+"-"+data.route_id;
 if(newFit!==fitKey){fitKey=newFit;setView([0,0,data.width,data.height]);}
 svg.replaceChildren();
 var defs=el("defs",{},svg),pattern=el("pattern",{id:"fine-grid",width:32,height:32,patternUnits:"userSpaceOnUse"},defs);
 el("circle",{cx:1,cy:1,r:.7,fill:"var(--grid)",opacity:.65},pattern);
 el("rect",{x:-100000,y:-100000,width:200000,height:200000,fill:"url(#fine-grid)"},svg);
 var back=el("g",{},svg);
 data.streets.forEach(function(coords){el("polyline",{points:points(coords),fill:"none",stroke:"var(--street)","stroke-width":2,"stroke-linecap":"round","stroke-linejoin":"round","vector-effect":"non-scaling-stroke"},back);});
 var roadLayer=el("g",{},svg), vehicleLayer, badgeLayer;
 data.roads.forEach(function(road){
  var group=el("g",{"class":"road","data-road-id":road.id,"aria-label":"Road "+road.id},roadLayer);
  el("polyline",{points:points(road.points),"class":"road-line",stroke:color(road.congestion),"stroke-width":5},group);
  el("polyline",{points:points(road.points),fill:"none",stroke:"transparent","stroke-width":22,"vector-effect":"non-scaling-stroke","pointer-events":"stroke"},group);
 });
 var routeLayer=el("g",{"pointer-events":"none"},svg);
 data.route.forEach(function(coords){el("polyline",{points:points(coords),fill:"none",stroke:"#8270be","stroke-width":4,"stroke-dasharray":"8 5","stroke-linecap":"round","vector-effect":"non-scaling-stroke"},routeLayer);});
 vehicleLayer=el("g",{},svg);
 data.roads.forEach(function(road){road.vehicles.forEach(function(v){
  el("circle",{cx:v.point[0],cy:v.point[1],r:3.5,fill:"#111820",stroke:"#fff","stroke-width":.6,"data-road-id":road.id,"aria-label":"Vehicle "+v.id+" on Road "+road.id},vehicleLayer);
 });});
 badgeLayer=el("g",{},svg);
 data.roads.forEach(function(road){
  var group=el("g",{"class":"road-badge"+(road.id===selected?" active":""),"data-road-id":road.id},badgeLayer);
  el("line",{x1:road.anchor[0],y1:road.anchor[1],x2:road.label[0],y2:road.label[1],"class":"leader"},group);
  el("circle",{cx:road.label[0],cy:road.label[1],r:14},group);
  var text=el("text",{x:road.label[0],y:road.label[1]},group);text.textContent=road.id;
 });
 var d=data.destination;
 el("path",{d:"M "+d[0]+" "+(d[1]-10)+" L "+(d[0]+10)+" "+d[1]+" L "+d[0]+" "+(d[1]+10)+" L "+(d[0]-10)+" "+d[1]+" Z",fill:"#b85363",stroke:"white","stroke-width":2},svg);
 var dest=el("text",{x:d[0],y:d[1]-19,"text-anchor":"middle",fill:"var(--destination)","font-size":12,"font-weight":650},svg);dest.textContent="Destination";
 setView(view);height();
}
function roadAt(target){var n=target.closest("[data-road-id]");return n&&data?data.roads.find(function(r){return r.id===n.dataset.roadId;}):null;}
svg.addEventListener("contextmenu",function(e){var road=roadAt(e.target);if(road){e.preventDefault();popup(road,e.clientX,e.clientY);}});
svg.addEventListener("pointermove",function(e){
 if(drag){
  var rect=svg.getBoundingClientRect(),dx=(e.clientX-drag.x)*view[2]/rect.width,dy=(e.clientY-drag.y)*view[3]/rect.height;
  if(Math.abs(e.clientX-drag.x)+Math.abs(e.clientY-drag.y)>3)drag.moved=true;
  setView([drag.view[0]-dx,drag.view[1]-dy,drag.view[2],drag.view[3]]);
  return;
 }
 if(!menu.hidden)return;
 var road=roadAt(e.target);
 if(!road){tip.hidden=true;return;}
 tip.replaceChildren();
 var strong=document.createElement("strong");strong.textContent="Road "+road.id;tip.appendChild(strong);
 tip.appendChild(document.createTextNode("Volume "+road.volume.toFixed(0)+" · Occupancy "+road.occupancy.toFixed(1)));
 tip.appendChild(document.createElement("br"));
 tip.appendChild(document.createTextNode("Current "+road.congestion.toFixed(1)+" · Predicted "+(road.prediction===null?"—":road.prediction.toFixed(1))));
 var rect=shell.getBoundingClientRect();
 tip.style.left=Math.min(e.clientX-rect.left+14,rect.width-230)+"px";
 tip.style.top=Math.max(40,Math.min(e.clientY-rect.top+14,rect.height-100))+"px";tip.hidden=false;
});
svg.addEventListener("pointerleave",function(){tip.hidden=true;});
svg.addEventListener("pointerdown",function(e){if(e.button!==0)return;closeMenu();drag={x:e.clientX,y:e.clientY,view:view.slice(),moved:false,target:e.target};svg.setPointerCapture(e.pointerId);svg.classList.add("dragging");});
svg.addEventListener("pointerup",function(e){if(!drag)return;if(!drag.moved){var road=roadAt(drag.target);if(road)selectRoad(road.id);}drag=null;svg.classList.remove("dragging");});
function zoom(factor,cx,cy){
 var x=cx===undefined?view[0]+view[2]/2:cx,y=cy===undefined?view[1]+view[3]/2:cy;
 var w=Math.max(180,Math.min(4000,view[2]*factor)),ratio=w/view[2];
 setView([x-(x-view[0])*ratio,y-(y-view[1])*ratio,w,view[3]*ratio]);
}
svg.addEventListener("wheel",function(e){
 e.preventDefault();closeMenu();
 var point=new DOMPoint(e.clientX,e.clientY).matrixTransform(svg.getScreenCTM().inverse());
 zoom(e.deltaY>0?1.12:1/1.12,point.x,point.y);
},{passive:false});
document.getElementById("zoom-in").onclick=function(){zoom(1/1.25);};
document.getElementById("zoom-out").onclick=function(){zoom(1.25);};
document.getElementById("fit").onclick=function(){setView([0,0,data.width,data.height]);};
document.getElementById("close-menu").onclick=closeMenu;
document.getElementById("increment").onclick=function(){input.value=String(Math.min(1000,(Number(input.value)||0)+1));updateCount();};
document.getElementById("decrement").onclick=function(){input.value=String(Math.max(1,(Number(input.value)||1)-1));updateCount();};
input.addEventListener("input",updateCount);
input.addEventListener("keydown",function(e){if(e.key==="Enter"){e.preventDefault();action("add");}});
document.getElementById("add-vehicles").onclick=function(){action("add");};
document.getElementById("remove-vehicles").onclick=function(){action("remove");};
document.getElementById("clear-vehicles").onclick=function(){action("clear");};
document.addEventListener("keydown",function(e){if(e.key==="Escape")closeMenu();});
document.addEventListener("pointerdown",function(e){if(!menu.hidden&&!menu.contains(e.target))closeMenu();});
function applyTheme(theme){
 if(!theme)return;
 var root=document.documentElement;
 root.dataset.theme=theme.base==="dark"?"dark":"light";
 [["--surface",theme.backgroundColor],["--secondary",theme.secondaryBackgroundColor],["--text",theme.textColor]].forEach(function(pair){if(pair[1])root.style.setProperty(pair[0],pair[1]);});
}
window.addEventListener("message",function(e){
 if(e.source!==window.parent||!e.data||e.data.type!=="streamlit:render")return;
 applyTheme(e.data.theme);
 if(e.data.args&&e.data.args.data)render(e.data.args.data);
});
window.addEventListener("resize",height);
post("streamlit:componentReady",{apiVersion:1});height();
})();
