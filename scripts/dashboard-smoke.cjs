// Opt-in on a NEW disposable server only. Set RF_PUPPETEER, RF_CHROME and RF_EVIDENCE.
// node scripts/dashboard-smoke.cjs http://127.0.0.1:PORT produce|failure|restart|drain|cancel
const assert = require('node:assert/strict');
const crypto = require('node:crypto');
const pp = require(process.env.RF_PUPPETEER || 'puppeteer-core');
const [base, mode] = process.argv.slice(2);
assert(/^http:\/\/127\.0\.0\.1:\d+$/.test(base));
const dest = process.env.RF_EVIDENCE;
assert(dest && process.env.RF_DISPOSABLE === base, 'Confirm the isolated server via RF_DISPOSABLE');
const wait = n=>new Promise(r=>setTimeout(r,n));
const jobs = async()=> (await (await fetch(base+'/jobs')).json()).jobs;
const get = async key=> (await (await fetch(base+'/jobs/'+key)).json());
(async()=>{
  const browser=await pp.launch({executablePath:process.env.RF_CHROME,headless:true,defaultViewport:{width:1460,height:970}});
  try {
    const p=await browser.newPage(), errors=[];
    p.on('pageerror',e=>errors.push(e.message));
    const shot=tag=>p.screenshot({path:`${dest}/${mode}-${tag}.png`});
    const text=s=>p.$eval(s,e=>e.textContent);
    const click=async s=>{await p.waitForSelector(s,{visible:true});await p.click(s)};
    const until=(s,t,timeout=30000)=>p.waitForFunction((s,t)=>document.querySelector(s)?.textContent.includes(t),{timeout},s,t);
    const before=await jobs();
    if(mode==='restart'){
      assert.equal(before.length,0);
      await p.goto(base+'/#jobs');await p.waitForSelector('#jobs-empty',{visible:true});await shot('empty');
    }else{
      assert.equal(before.length,0,'use empty work root');
      await p.goto(base+'/');await click('#nav-env');await click('#profile-check');
      await until('#profile-report','Studio renderer');await shot('profile');
      await p.goto(base+'/studio');await p.waitForSelector('#narrator option');
      await shot('launch');
      await p.type('#name','sun');await p.type('#topic','How a sundial works');
      await p.type('#script','As Earth turns, a shadow sweeps across the sundial.');
      await p.$eval('#seconds',e=>e.value=5);
      if(mode==='produce'){
        // Lose the first response *after* the backend accepted it.
        await p.evaluate(()=>{const f=window.fetch; let drop=true; window.fetch=async(...a)=>{const r=await f(...a);if(drop&&String(a[0]).endsWith('/p/sun')&&a[1]?.method==='POST'&&r.ok){drop=false;throw new TypeError('lost reply')}return r}});
      }
      await p.$eval('[value=produce]',e=>{e.click();e.click()});
      await p.waitForFunction(()=>location.hash.startsWith('#job='));
      const id=p.url().split('=')[1];assert.equal((await jobs()).length,1);
      assert.equal(await text('#jobKey'),id);assert(await p.$eval('#blank',e=>e.hidden));
      await until('#jobStage','/');console.log(id,await text('#jobStage'));await shot('accepted');
      if(mode==='produce'){
        await p.reload();await until('#jobKey',id);await until('#jobStage','/');
        await p.setOfflineMode(true);await until('#connection','reconnecting');await shot('offline');
        await p.setOfflineMode(false);await p.waitForFunction(()=>!document.querySelector('#connection').textContent);
        const queued=await p.evaluate(async()=>{
          const brief={topic:'Light',script:['A prism splits light.']};
          const ids=[];for(const name of ['prism','glass']) ids.push((await (await fetch('/studio/api/p/'+name,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({action:'plan',brief})})).json()).id);
          return ids;
        });
        for(const key of queued){
          assert.equal((await get(key)).status,'queued');
          await p.goto(base+'/studio#job='+key);await until('#jobKey',key);
          p.once('dialog',d=>d.accept());await click('#cancelProduction');await until('#jobStage','cancell');
        }
        await shot('cancelling');await p.goto(base+'/studio#job='+id);await until('#jobKey',id);
        let last='';
        for(let n=0;n<480;n++){
          const j=await get(id);if(last!==j.stage){last=j.stage;console.log(j.status,j.stage,j.elapsed);await shot('stage-'+n)}
          if(['completed','failed','cancelled'].includes(j.status)) break;
          await wait(1000);
        }
        const j=await get(id);assert.equal(j.status,'completed',j.error);
        await p.waitForSelector('#result video');await p.$eval('#result video',async v=>{v.muted=true;await v.play()});
        await p.waitForFunction(()=>document.querySelector('#result video').currentTime>.25);await shot('completed');
        const buf=await (await fetch(base+'/jobs/'+id+'/artifact')).arrayBuffer();
        assert.equal(crypto.createHash('sha256').update(Buffer.from(buf)).digest('hex'),j.release.sha);
        console.log('verified',j.release);
        for(const key of queued) assert.equal((await get(key)).status,'cancelled');
        await p.goto(base+'/#jobs');await p.waitForSelector('#jobs-list input');await shot('history');
        await click('[data-act=delete]');await click('#confirm-remove [value=keep]');assert.equal((await jobs()).length,3);
        await click('[data-act=delete]');await click('#confirm-remove [value=delete]');await until('#remove-result','1 removed');
        await p.waitForFunction(()=>document.querySelectorAll('#jobs-list input').length===2);
        await p.$$eval('#jobs-list input',els=>els.forEach(e=>e.click()));await shot('selected');
        await click('#remove-selected');await until('#confirm-remove','2 finished');await shot('confirmation');
        await click('#confirm-remove [value=delete]');await until('#remove-result','2 removed');await shot('removed');assert.equal((await jobs()).length,0);
      } else if(mode==='failure'){
        await until('#jobStage','failed',90000);await shot('failure');
      }
    }
    await click('#stop-server');await click('[data-policy=keep]');
    await click('#stop-server');const policy=['drain','cancel'].includes(mode)?mode:'idle';
    await p.waitForSelector(`[data-policy=${policy}]`);await shot('shutdown');
    if(policy==='cancel')p.once('dialog',d=>d.accept());
    await click(`[data-policy=${policy}]`);await until('dialog p','Server ');await shot('stopping');
    await until('dialog p','disconnected',480000);await shot('disconnected');
    await assert.rejects(fetch(base+'/health'));assert.deepEqual(errors,[]);console.log('PASS',mode);
  } finally {await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
