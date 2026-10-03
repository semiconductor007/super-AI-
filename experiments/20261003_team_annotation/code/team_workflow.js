/* Team-only extension. The historical pilot package remains unchanged. */
'use strict';
const clone=o=>JSON.parse(JSON.stringify(o));
const mode=()=>$('workMode').value;
const person=()=>$('reviewer').value.trim();
const hasSaved=(()=>{try{return !!localStorage.getItem(storageKey);}catch{return false;}})();
if(!hasSaved&&window.TEAM_SEED){
  for(const incoming of window.TEAM_SEED.clips){
    const target=state.clips.find(c=>c.clip_id===incoming.clip_id);
    if(target){Object.assign(target,clone(incoming));target.annotator=window.TEAM_SEED.reviewer;
      target.annotation_complete=!!incoming.full_video_reviewed;target.secondary_review_complete=false;
      target.primary_events_snapshot=clone(incoming.events);target.preexisting_annotation=true;}
  }
  state.reviewer=window.TEAM_SEED.reviewer;
}
state.workflow_version=1;state.assignment_id=data.assignment.owner;
for(const c of state.clips){c.annotation_complete=!!c.annotation_complete;c.secondary_review_complete=!!c.secondary_review_complete;}
$('reviewer').value=state.current_person||'';
$('workMode').value=state.review_mode||'annotation';
function updateTeam(){
  const a=state.clips.filter(c=>c.annotation_complete).length,r=state.clips.filter(c=>c.secondary_review_complete).length;
  $('teamProgress').textContent=`第 ${data.assignment.owner} 份：${data.clips.length} 段 · 指定 ${data.assignment.owner} 初标 → ${data.assignment.reviewer} 复核。已初标 ${a}/${data.clips.length}，已复核 ${r}/${data.clips.length}。姓名填实际姓名或昵称；每次结束都导出 JSON。`;
  $('complete').parentElement.lastChild.textContent=mode()==='annotation'?' 我已通看并完成本段初标，疑点已记为不确定':' 我已完整看过本段，检查了漏标和已有记录，完成第二人复核';
  $('complete').checked=mode()==='annotation'?!!label().annotation_complete:!!label().secondary_review_complete;
}
function permitEdit(){
  if(!person()){tell('请先填写你的姓名或队内昵称。');return false;}
  if(mode()==='secondary_review'){
    if(!label().annotation_complete){tell('本段尚未完成初标；请先让标注者完成并导出。');return false;}
    if(person()===label().annotator){tell('第二人复核请由另一位队友完成，并填写其姓名。');return false;}
    if(!label().primary_events_snapshot)label().primary_events_snapshot=clone(label().events);
    label().secondary_reviewer=person();
  }else if(label().annotation_complete&&label().annotator&&person()!==label().annotator){
    tell('已有初标记录；另一位队友修改请切换到“复核队友”。');return false;
  }
  return true;
}
function changed(){
  const c=label();c.secondary_review_complete=false;
  if(mode()==='annotation'){c.annotator=person();c.annotation_complete=false;c.full_video_reviewed=false;delete c.primary_events_snapshot;}
  else{c.full_video_reviewed=c.annotation_complete;c.secondary_reviewer=person();}
  save();updateTeam();
}
const originalAdd=add;
add=function(type){
  if(!permitEdit())return;
  const end=type==='uncertain'?Number($('uncertainEnd').value):fid+Number($('between').checked);
  if(label().events.some((e,i)=>i!==editing&&(e.event_type==='uncertain'||type==='uncertain')&&e.frame_id<=end&&fid<=(e.end_frame_id??e.frame_id))){
    tell('这个区间与已有记录冲突，请先修改已有记录；不确定区间不能盖住确定事件。');return;
  }
  const before=JSON.stringify(label().events);originalAdd(type);
  if(before!==JSON.stringify(label().events))changed();
};
const originalRenderList=renderList;
renderList=function(){originalRenderList();for(const row of $('eventList').querySelectorAll('.event')){
  const del=row.lastElementChild,old=del.onclick;del.onclick=()=>{if(permitEdit()){old();changed();}};
}updateTeam();};
const originalRender=render;let videoClip=null;
render=function(frame){originalRender(frame);if(videoClip!==clip().clip_id){videoClip=clip().clip_id;$('originalVideo').src=clip().video;}
  updateTeam();};
$('fromVideo').onclick=()=>{pause();const ts=$('originalVideo').currentTime+clip().video_time_origin;
  let best=0;for(let i=1;i<clip().frames.length;i++)if(Math.abs(clip().frames[i].timestamp-ts)<Math.abs(clip().frames[best].timestamp-ts))best=i;
  render(best);tell('已跳到附近原始帧；请用左右箭头确认接触区间。');};
$('reviewer').oninput=()=>{state.current_person=person();save();};
$('workMode').onchange=()=>{pause();state.review_mode=mode();save();updateTeam();tell('已切换工作阶段，没有修改事件。');};
$('complete').onchange=()=>{
  const checked=$('complete').checked;if(!permitEdit()){updateTeam();return;}
  const c=label();
  if(mode()==='annotation'){
    c.annotator=person();state.reviewer=person();c.annotation_complete=checked;c.full_video_reviewed=checked;
    c.secondary_review_complete=false;
    if(checked)c.primary_events_snapshot=clone(c.events);
  }else{c.secondary_reviewer=person();c.secondary_review_complete=checked;c.full_video_reviewed=c.annotation_complete;}
  c[mode()==='annotation'?'annotation_completed_at':'secondary_review_completed_at']=checked?new Date().toISOString():null;
  save();updateTeam();tell(checked?'本段阶段完成。每次结束请导出 JSON。':'已取消本段阶段完成状态。');
};
function checkIncoming(incoming){
  if(incoming.package_id!==data.package_id||incoming.inventory_sha256!==data.inventory_sha256||!Array.isArray(incoming.clips)||incoming.clips.length!==data.clips.length)throw new Error('不是这份分工包的 JSON；请用对应字母的压缩包');
  const seen=new Set();for(const c of incoming.clips){
    const p=data.clips.find(p=>p.clip_id===c.clip_id);if(!p||seen.has(c.clip_id)||p.video_sha256!==c.video_sha256||!Array.isArray(c.events))throw new Error('视频列表或指纹不匹配');seen.add(c.clip_id);
    const eventFrames=new Set();for(const e of c.events){
      const end=e.end_frame_id??e.frame_id;
      if(!Number.isInteger(e.frame_id)||!Number.isInteger(end)||e.frame_id<0||end<e.frame_id||end>=p.frames.length||eventFrames.has(e.frame_id)||!['bounce','racket','uncertain'].includes(e.event_type)||Math.abs(e.timestamp-p.frames[e.frame_id].timestamp)>1e-6)throw new Error('事件帧号、时间或类型不合法');
      if(e.event_type!=='uncertain'&&end!==e.frame_id+Number(e.timing_status==='between_frames'))throw new Error('确定事件只能标一帧或相邻两帧');
      if(e.timestamp_end!=null&&Math.abs(e.timestamp_end-p.frames[end].timestamp)>1e-6)throw new Error('结束帧时间不匹配');
      eventFrames.add(e.frame_id);
    }
  }
}
$('import').onchange=async e=>{pause();try{
  const incoming=JSON.parse(await e.target.files[0].text());checkIncoming(incoming);
  if(state.clips.some(c=>c.events.length)&&!confirm('导入将替换本浏览器当前草稿。请先导出保存。确认已经备份并继续导入？'))return;
  state=incoming;state.current_person='';state.review_mode='secondary_review';state.workflow_version=1;
  for(const c of state.clips){c.annotation_complete=!!c.annotation_complete;c.secondary_review_complete=!!c.secondary_review_complete;if(c.annotation_complete&&!c.primary_events_snapshot)c.primary_events_snapshot=clone(c.events);}
  $('reviewer').value='';$('workMode').value='secondary_review';save();render(0);tell('已导入队友标注并切到复核。填写你自己的姓名，再完整观看和检查。');
}catch(error){tell('导入失败：'+error.message);}finally{e.target.value='';}};
$('export').onclick=()=>{
  pause();const result=clone(state);result.exported_at=new Date().toISOString();result.workflow_version=1;
  result.ready_for_training=false;result.remaining_gate='Resolve uncertainty and freeze independent source split before training';
  for(const c of result.clips){c.review_status=c.annotation_complete&&c.annotator?'primary_review_complete':'draft';
    c.full_video_reviewed=!!c.annotation_complete;c.secondary_review_complete=!!(c.secondary_review_complete&&c.secondary_reviewer&&c.secondary_reviewer!==c.annotator);
    c.team_review_status=c.secondary_review_complete?'second_review_complete':c.annotation_complete?'awaiting_second_review':'draft';
    for(const ev of c.events)ev.review_status=c.review_status;
  }
  if(!result.reviewer)result.reviewer=result.clips.find(c=>c.annotator)?.annotator||person();
  const text=JSON.stringify(result,null,2);$('exportText').value=text;$('exportPanel').hidden=false;
  const url=URL.createObjectURL(new Blob([text],{type:'application/json'})),a=document.createElement('a');a.href=url;
  a.download=`${data.assignment.owner}_${mode()==='annotation'?'初标':'复核'}_${(person()||'草稿').replace(/[\\/:*?"<>|]/g,'_')}_${Date.now()}.json`;
  document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);
  tell('已生成 JSON，请检查下载文件。交接时保留初标 JSON 和复核 JSON；不同浏览器不会自动同步。');
};
render(fid);save();
