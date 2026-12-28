const assert = require('node:assert/strict');
const {chromium} = require('playwright');
const origin = process.argv[2];

async function exercise(browser) {
  const page = await browser.newPage({reducedMotion: 'reduce'});
  const errors = [];
  page.on('pageerror', e => errors.push(String(e)));
  page.setDefaultTimeout(5000);
  const job = {id: 'b'.repeat(32), name: 'dawn', args: {kind:'studio', mode:'plan'},
    stage: 'Planning scenes', status: 'running', attempt: 1, elapsed: 3, updated: 1, log: []};
  let disconnected = false;
  // Only the active Studio attempt and environment probe are simulated. All
  // project, review and saved footage requests use the real development server.
  await page.route('**/*', async route => {
    const url = new URL(route.request().url());
    if (url.origin !== origin) return route.abort();
    if (url.pathname === '/api/doctor') return route.fulfill({json:{ready:true}});
    if (url.pathname === '/jobs/'+job.id) return disconnected ? route.abort() : route.fulfill({json:job});
    if (url.pathname === '/jobs') {
      const data = await (await route.fetch()).json();
      data.jobs.push(job);
      return route.fulfill({json:data});
    }
    return route.continue();
  });
  await page.goto(origin);
  await page.fill('#topic','A working idea');
  await page.click('#nav-motion');
  await page.fill('#m-prompt','A separate quick motion draft');
  await page.click('#nav-studio');
  await page.selectOption('#projects','dawn');
  await page.waitForSelector('#board:not([hidden])');
  await page.locator('#timeline button').nth(1).press('Enter');
  assert.equal(await page.locator('#timeline button').nth(1).evaluate(b => b.matches(':focus-visible')),true);
  assert.match(await page.innerText('#sceneTitle'),/2 \/ 2/);
  await page.getByLabel('Headline').fill('Cloud study');
  assert.match(await page.innerText('#story-preview'),/Cloud study/);
  page.once('dialog', d => d.dismiss());
  await page.click('#remove');
  assert.equal(await page.locator('#timeline button').count(),2);
  await page.selectOption('#projects','dusk');
  await page.waitForSelector('#title:text-is("Dusk")');
  await page.selectOption('#projects','dawn');
  await page.waitForSelector('#title:text-is("Dawn")');
  assert.equal(await page.getByLabel('Headline').inputValue(),'Cloud study');
  await page.reload();
  await page.waitForSelector('#title:text-is("Dawn")');
  assert.equal(await page.getByLabel('Headline').inputValue(),'Cloud study');
  await page.selectOption('#projects','');
  assert.equal(await page.inputValue('#topic'),'A working idea');
  await page.click('#nav-motion');
  assert.equal(await page.inputValue('#m-prompt'),'A separate quick motion draft');
  await page.waitForSelector('#foot-stage:text("Planning scenes")');
  await page.click('#foot-open');
  await page.waitForSelector('#jobStage:text("Planning scenes")');
  disconnected = true;
  await page.waitForSelector('#connection:text("reconnecting")');
  disconnected = false;
  job.status='completed';
  await page.waitForSelector('#jobStage:text("completed")');
  assert.match(await page.innerText('#result'), /plan only/i);
  assert.equal(await page.locator('#result a').count(),0);
  await page.click('#editProduction');
  await page.waitForSelector('#title:text-is("Dawn")');
  const review = async (id, action) => {
    const response = page.waitForResponse(r => r.url().endsWith('/review') && r.request().method()==='POST');
    if (action==='regenerate') page.once('dialog', d=>d.accept());
    await page.click(`#${id} [data-action="${action}"]`);
    const result = await response;
    assert.equal(result.status(),200,await result.text());
    return result.json();
  };
  const edited = await review('scene-review','edit');
  assert.equal(edited.project.scenes[1].title,'Cloud study');
  await review('scene-review','accept');
  await review('scene-review','lock');
  assert(await page.getByLabel('Headline').isDisabled());
  await review('scene-review','unlock');
  await review('scene-review','regenerate');
  await page.waitForSelector('#story-preview strong:text-is("High clouds")');
  await page.click('#nav-jobs');
  await page.click('[data-id="123456789abc"] [data-act="open"]');
  await page.fill('#cut-start','1');
  const change = await review('cut-review','edit');
  assert.equal(change.edl.clips[0].start,1);
  await review('cut-review','accept');
  await review('cut-review','lock');
  assert(await page.locator('#cut-start').isDisabled());
  await page.locator('#cut-list button').nth(1).click();
  const next = await review('cut-review','regenerate');
  assert(next.items[0].locked);
  assert.equal(next.items[1].value.why,'New ending');
  const download = await page.request.get(origin+await page.getAttribute('#review-edl','href'));
  assert.deepEqual((await download.json()).clips,next.edl.clips);
  await page.click('#nav-env');
  await page.click('#model-check');
  await page.waitForFunction(() => document.querySelector('#model-info').textContent.includes('Parakeet'));
  assert(await page.isVisible('#model-verify'));
  await page.selectOption('#managed-model','sortformer');
  await page.waitForFunction(() => document.querySelector('#model-info').textContent.includes('Sortformer'));
  assert(await page.locator('#diarization_engine option[value="sortformer"]').count());
  for (const width of [1440,768,375,320]) {
    await page.setViewportSize({width,height:800});
    for (const mode of ['studio','motion','forge','jobs','env']) {
      await page.click('#nav-'+mode);
      const fits = await page.evaluate(() => [document.body, document.querySelector('.view:not(.hidden)'),
        document.querySelector('footer')].every(el => el.scrollWidth <= el.clientWidth + 1));
      assert(fits,`${mode} overflow at ${width}`);
    }
  }
  assert.deepEqual(errors,[]);
}
chromium.launch().then(async browser => {
  try { await exercise(browser); } finally { await browser.close(); }
}).catch(e => { console.error(e); process.exitCode = 1; });
