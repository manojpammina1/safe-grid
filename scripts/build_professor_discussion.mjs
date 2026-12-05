// Run buildBatch through Artifact Session with its existing presentation.
import fs from 'node:fs/promises';
import { defineLayoutSlot, fillLayoutSlot, addSlideNumber } from 'file:///C:/Users/manoj/.codex/plugins/cache/openai-primary-runtime/presentations/26.1204.10027/skills/presentations/container_tools/native_layout_slots.mjs';
import { makeSpeakerNotesParagraphs } from 'file:///C:/Users/manoj/.codex/plugins/cache/openai-primary-runtime/presentations/26.1204.10027/skills/presentations/container_tools/artifact_tool_utils.mjs';

const ROOT='C:/Users/manoj/Desktop/Freevidya/SAFE-GRID';
const DATA=ROOT+'/reports/dissertation_meeting_20261204/presentation_content.json';
const C={navy:'#112D40',teal:'#007F82',amber:'#AE6217',ink:'#172D3A',muted:'#526776',pale:'#EDF4F3',paper:'#FCFCF8',line:'#CBD6DC',white:'#FFFFFF'};
const font='Arial';
function text(slide,name,value,x,y,w,h,size=20,color=C.ink,bold=false){
 const s=slide.shapes.add({name,geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{style:'solid',fill:'none',width:0}});
 s.text=value;s.text.style={fontSize:size+'pt',typeface:font,color,bold,insets:0,verticalAlignment:'top',autoFit:'none'};return s;
}
function rect(slide,name,x,y,w,h,fill=C.pale){return slide.shapes.add({name,geometry:'rect',position:{left:x,top:y,width:w,height:h},fill,line:{style:'solid',fill:'none',width:0}});}
function panel(slide,p,x,y,w){
 text(slide,'Panel heading',p.heading,x,y,w,45,23,C.navy,true);
 text(slide,'Explanation',p.body,x,y+59,w,p.height??170,p.size??20);
 if(p.detail) text(slide,'Supporting detail',p.detail,x,y+250,w,105,17,C.muted);
}
function diagram(slide,nodes,{top=230,left=72,width=1136,height=105,labels=[]}={}){
 const gap=32,w=(width-gap*(nodes.length-1))/nodes.length;
 const shapes=nodes.map((n,i)=>{
 const x=left+i*(w+gap);const s=rect(slide,'Process stage',x,top,w,height,i===0?C.navy:C.pale);
 text(slide,'Stage label',n,x+14,top+24,w-28,height-28,19,i===0?C.white:C.navy,true);
 if(labels[i])text(slide,'Stage explanation',labels[i],x,top+height+24,w,130,17,C.muted);
 return s;});
 for(let i=0;i<shapes.length-1;i++)slide.shapes.connect(shapes[i],shapes[i+1],{kind:'straight',fromSide:'right',toSide:'left',line:{style:'solid',fill:C.teal,width:2},tail:{type:'triangle',width:'sm',length:'sm'}});
}
function table(slide,spec){
 const rows=spec.rows,cols=rows[0].length;
 const t=slide.tables.add({rows:rows.length,columns:cols,left:72,top:spec.top??203,width:1136,height:spec.height??350,columnWidths:spec.widths,values:rows});
 t.styleOptions={headerRow:true,bandedRows:false};
 t.borders.assign({style:'solid',fill:C.line,width:0.7});
 for(let r=0;r<rows.length;r++)for(let c=0;c<cols;c++){
 const cell=t.getCell(r,c);cell.fill=r===0?C.navy:(r%2===1?C.white:C.pale);
 cell.text.style={typeface:font,fontSize:(spec.size??18)+'pt',color:r===0?C.white:C.ink,bold:r===0,verticalAlignment:'middle',alignment:(spec.numeric?.includes(c)&&r>0)?'right':'left',insets:{left:12,right:12,top:8,bottom:8}};
 }
 return t;
}
function layout(p){
 let l=p.layouts.items.find(x=>x.name==='Safe-Grid discussion body');
 if(l)return l;
 const m=p.masters.add('Safe-Grid discussion master');
 addSlideNumber(m,{position:{left:1164,top:666,width:44,height:24},style:{fontSize:'10pt',typeface:font,color:C.muted,alignment:'right',insets:0}});
 l=p.layouts.add('Safe-Grid discussion body');l.setParentLayoutId(m.id);
 defineLayoutSlot(l,{name:'Section',type:'body',index:0,position:{left:72,top:33,width:1136,height:24},style:{fontSize:'11pt',typeface:font,color:C.teal,insets:0}});
 defineLayoutSlot(l,{name:'Title',type:'title',index:1,position:{left:72,top:73,width:1136,height:59},style:{fontSize:'32pt',typeface:font,color:C.navy,bold:true,insets:0}});
 defineLayoutSlot(l,{name:'Subtitle',type:'subtitle',index:2,position:{left:72,top:139,width:1136,height:52},style:{fontSize:'17.5pt',typeface:font,color:C.muted,insets:0}});
 defineLayoutSlot(l,{name:'Source',type:'body',index:3,position:{left:72,top:658,width:1060,height:37},style:{fontSize:'9.5pt',typeface:font,color:C.muted,italic:true,insets:0}});
 return l;
}
function fill(slide,l,index,value){fillLayoutSlot(slide,l.placeholders.getAll().find(s=>s.placeholderIndex===index),value);}
export async function buildBatch({presentation,input}){
 const deck=JSON.parse(await fs.readFile(DATA,'utf8'));
 if(input.start===0){
 const s=presentation.slides.getItem(0);s.size={width:1280,height:720};s.background.fill=C.navy;
 if(s.shapes.items.length)throw new Error('Cover is already populated; inspect before retrying');
 rect(s,'Cover accent',72,86,9,82,C.teal);
 text(s,'Title','Safe-Grid',107,84,1040,100,54,C.white,true);
 text(s,'Subtitle','Forecasting evidence and a\ncybersecurity dissertation direction',107,220,1050,158,34,C.white);
 text(s,'Presenter','Manoj Pammina',107,449,1030,45,23,C.white,true);
 text(s,'Audience','Discussion with Professor Weichao Wang',107,510,1030,40,19,'#C5D5DD');
 const date=text(s,'Date','4 December 2026',107,565,1030,33,16,'#C5D5DD');date.text.italic=true;
 text(s,'Research status','Proposed dissertation scope for advisor discussion',107,644,1030,30,12,'#C5D5DD');
 s.speakerNotes.text=makeSpeakerNotesParagraphs({cues:deck.slides[0].notes,sources:deck.slides[0].sources});
 return {added:1,count:presentation.slides.items.length};
 }
 const l=layout(presentation);
 for(let i=input.start;i<input.end;i++){
 const d=deck.slides[i];
 if(presentation.slides.items.length!==i)throw new Error('Unexpected saved slide count at '+i);
 const s=presentation.slides.add({layoutId:l.id,width:1280,height:720});s.background.fill=C.paper;
 fill(s,l,0,d.section);fill(s,l,1,d.title);fill(s,l,2,d.subtitle);fill(s,l,3,d.sourceLine);
 if(d.kind==='columns'){
  const w=d.panels.length===2?536:352;
  d.panels.forEach((p,j)=>panel(s,p,72+j*(w+32),224,w));
 }else if(d.kind==='table'){
  table(s,d.table);if(d.takeaway)text(s,'Interpretation',d.takeaway,72,d.table.top+(d.table.height??350)+28,1136,70,18,C.navy,true);
 }else if(d.kind==='diagram'){
  diagram(s,d.nodes,d.diagram??{});
  if(d.takeaway)text(s,'Interpretation',d.takeaway,72,546,1136,72,20,C.navy,true);
 }else if(d.kind==='question'){
  text(s,'Research question',d.question,72,218,1136,140,28,C.navy,true);
  d.panels.forEach((p,j)=>panel(s,p,72+j*584,394,552));
 }else if(d.kind==='gates'){
  d.gates.forEach((g,j)=>{
   const y=213+j*94;text(s,'Gate number',String(j+1).padStart(2,'0'),72,y,68,54,25,C.teal,true);
   text(s,'Panel heading',g.heading,160,y,1020,35,21,C.navy,true);
   text(s,'Gate explanation',g.body,160,y+40,1020,48,17,C.muted);
  });
 }else if(d.kind==='terms'){
  d.terms.forEach((g,j)=>{text(s,'Term',g[0],72,214+j*82,265,45,21,C.navy,true);text(s,'Definition',g[1],370,214+j*82,838,63,18);});
 }else throw new Error('Unknown slide kind '+d.kind);
 s.speakerNotes.text=makeSpeakerNotesParagraphs({cues:d.notes,sources:d.sources});
 }
 return {added:input.end-input.start,count:presentation.slides.items.length};
}
