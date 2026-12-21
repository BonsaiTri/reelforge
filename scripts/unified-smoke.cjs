// Run against a disposable --ready-file dashboard. No user data or provider calls.
const assert = require('node:assert/strict');
const path = require('node:path');
const pp = require(process.env.RF_PUPPETEER || 'puppeteer-core');
(async()=>{
 const [base, dest] = process.argv.slice(2);
 assert.match(base,/^http:\/\/127\.0\.0\.1:\d+\/$/);
 const browser=await pp.launch({executablePath:process.env.RF_CHROME,headless:true,defaultViewport:{width:1420,height:880}});
 try {
  const p=await browser.newPage(), errors=[];
  p.on('pageerror',e=>{console.log(e.message);errors.push(e.message)});
  await p.goto(base+'studio');
  await p.waitForSelector('#narrator option',{timeout:10000});
  assert.equal(p.url(),base);
  assert.deepEqual(await p.evaluate(()=>Array.from(document.querySelectorAll('[id]'),e=>e.id).filter((v,i,a)=>a.indexOf(v)!==i)),[]);
  const packed=await p.evaluate(async()=> (await (await fetch('/api/options')).json()).packaged);
  if(process.env.RF_FULL_PACK){
   assert.deepEqual(packed,{reframe:true,denoise:true,ming:true});
   await p.waitForFunction(()=>document.querySelector('#m-voice_backend').value==='ming-local');
   for(const id of ['reframe','denoise','ming'])assert.match(await p.$eval('#'+id+'-pack',el=>el.textContent),/installed/);
  }
  await p.type('#name','draft');
  for(const width of [1420,900,480]){
   await p.setViewport({width,height:880});
   for(const view of ['studio','forge','motion','jobs','env']){
    await p.click('#nav-'+view);
    await p.waitForSelector('#view-'+view,{visible:true,timeout:4000});
    if(view==='env'){
     await p.click('#profile-check');
     await p.waitForSelector('#checks .check',{timeout:60000});
     await p.waitForFunction(()=>document.querySelector('#profile-report').textContent.includes('Network:'));
    }
    await new Promise(r=>setTimeout(r,200));
    const dims=await p.evaluate(()=>[...document.querySelectorAll('.view:not(.hidden)')].map(e=>[e.id,e.clientWidth,e.scrollWidth]));
    console.log(width,view,dims);assert.equal(dims.length,1);assert.equal(dims[0][1],dims[0][2]);
    await p.screenshot({path:path.join(dest,view+'-'+width+'.png')});
   }
   await p.click('#show-servers');
   assert(await p.$eval('#probe',e=>e.closest('details').open));
   assert.equal(await p.$eval('#name',e=>e.value),'draft');
  }
  assert.deepEqual(errors,[]);
  console.log('PASS unified workspace');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
