/* Shared controls, served only by the local dashboard. */
const RF = (() => {
  async function request(path, options={}) {
    const r = await fetch(path, {cache:'no-store',signal:AbortSignal.timeout(10000),...options});
    const body = await r.json();
    if (!r.ok) {
      const err = new Error(typeof body.detail==='string' ? body.detail : (body.detail||[]).map(x=>x.loc.join('.')+': '+x.msg).join('; ') || r.statusText);
      err.status=r.status; throw err;
    }
    return body;
  }
  async function command(path,body) {
    const {token} = await request('/api/session');
    return request(path,{method:'POST',headers:{'Content-Type':'application/json','X-ReelForge-Session':token},body:JSON.stringify(body)});
  }
  const stop=document.createElement('button');
  stop.className='pill'; stop.id='stop-server'; stop.textContent='Stop ReelForge';
  document.querySelector('header').append(stop);
  const dialog=document.createElement('dialog');
  dialog.style.cssText='margin:auto;width:min(470px,94vw);background:#16232b;color:#eef6f6;border:1px solid #425159;padding:25px;border-radius:14px;font:15px/1.55 system-ui';
  dialog.innerHTML=`<style>dialog::backdrop{background:#030810af}#stop-options{display:grid;gap:10px;margin-top:18px}#stop-options button{padding:10px;color:white;background:#243a46;border-radius:7px;border:none;cursor:pointer}#stop-options button:hover{background:#375161}#stop-options [data-policy=cancel]{color:#ffb0a4}</style>
    <strong style="font-size:20px">Stop ReelForge</strong><p role="status" style="margin:16px 0"></p><div id="stop-options"></div>`;
  document.body.append(dialog);
  const message=dialog.querySelector('p'), options=dialog.querySelector('div');
  function choice(text,policy,action){
    const b=document.createElement('button'); b.textContent=text; b.dataset.policy=policy;
    b.onclick=action; options.append(b);
  }
  function display(text){message.textContent=text;options.replaceChildren();}
  function view(state){
    if(!state.policy) return;
    stop.textContent='Stopping…';
    display(`Server ${state.phase} · ${state.active} job(s) remaining. New jobs are blocked. Use the shortcut to restart after shutdown.`);
    setTimeout(async()=>{
      try{
        const next=await request('/api/system');
        if(next.owner.instance!==state.owner.instance) return location.reload();
        view(next);
      }catch{
        display('Shutdown accepted. Dashboard disconnected; final process exit is not confirmed. Click the ReelForge shortcut to reconnect or restart.');
        stop.textContent='Disconnected';
      }
    },500);
  }
  function failed(e){
    display(e.status ? e.message : 'Cannot confirm the server state. Reconnect or reopen ReelForge.');
    choice('Close','close',()=>dialog.close());
  }
  stop.onclick=async()=>{
    dialog.showModal(); display('Checking active work…');
    try{
      const state=await request('/api/system');
      if(!dialog.open) return;
      if(state.policy) return view(state);
      const {active,intent}=state;
      display(active ? `${active} active job(s), including queued work. Drain finishes all accepted work. Cancel stops queued work and requests cancellation at safe checkpoints. Both options block new jobs.` : 'No active jobs. Stop the local server? Use the ReelForge shortcut to start it again.');
      async function send(policy){
        if(policy==='cancel'&&!confirm(`Cancel all ${active} job(s) and stop ReelForge? In-progress work may be lost.`)) return;
        display('Requesting shutdown…');
        try{view(await command('/api/system/shutdown',{policy,intent}));}catch(e){failed(e);}
      }
      choice('Keep running','keep',()=>dialog.close());
      if(active){
        choice('Finish running and queued jobs, then stop','drain',()=>send('drain'));
        choice('Cancel jobs and stop','cancel',()=>send('cancel'));
      }else choice('Stop server','idle',()=>send('idle'));
    }catch(e){failed(e);}
  };
  request('/api/system').then(state=>{if(state.policy) stop.click();}).catch(()=>{});
  return {request,command};
})();
