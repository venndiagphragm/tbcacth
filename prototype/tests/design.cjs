/* UI-only checks: simulated screens are not inference or medical validation. */
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path'),os=require('node:os');
let pw;try{pw=require('playwright');}catch{pw=require(path.join(os.homedir(),'.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright'));}
const BASE=process.env.BASE_URL||'http://localhost:8765',OUT=path.resolve(__dirname,'../test-results');
fs.mkdirSync(OUT,{recursive:true});

(async()=>{
 const browser=await pw.chromium.launch({channel:'chrome',headless:true});
 try{
  for(const width of [320,390,768,1440]){
   const context=await browser.newContext({viewport:{width,height:844},acceptDownloads:true});
   const page=await context.newPage(),errors=[];let predictions=0;
   page.on('pageerror',e=>errors.push(e.message));
   page.on('request',r=>{if(r.url().endsWith('/api/analyze'))predictions++;});
   await page.goto(BASE);await page.evaluate(()=>document.fonts.ready);
   assert.equal(await page.title(),'TBCatch: Dengarkan batukmu');
   assert.equal(await page.locator('html').getAttribute('lang'),'id');
   assert.equal((await context.request.get(BASE+'/api/demo')).status(),503);
   async function fits(){assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),`Overflow at ${width}px`);}
   await fits();await page.screenshot({path:path.join(OUT,`preview-${width}-home.png`)});
   await page.locator('#about details').first().locator('summary').click();
   assert(await page.locator('#about details').first().evaluate(e=>e.open));
   await page.keyboard.press('Tab');
   await page.locator('.hero-foot a[href="#check"]').click();
   await page.locator('#preview-tools').waitFor({state:'visible'});
   assert(await page.locator('#landing').isHidden());await fits();
   await page.locator('#preview-tools summary').click();
   await page.locator('[data-preview="permission"]').click();
   assert.match(await page.locator('#pulse-error').innerText(),/izin kamera ditolak/);
   await page.locator('[data-preview="weak"]').click();
   assert.match(await page.locator('#pulse-error').innerText(),/belum stabil/);
   await page.locator('[data-preview="empty"]').click();
   assert(await page.locator('#analyze-button').isDisabled());
   await page.locator('[data-preview="audio"]').click();
   await page.locator('#analyze-button').click();
   assert(await page.locator('#questionnaire-panel').isVisible());await fits();
   await page.locator('#age').fill('');
   await page.locator('#questionnaire-button').click();
   assert(await page.locator('#questionnaire-panel').isVisible());
   await page.locator('#age').fill('42');
   await page.locator('input[name="tb_prior"][value="1"]').check();
   assert(await page.locator('#prior-types').isVisible());
   await page.locator('input[name="tb_prior_Unknown"]').check();
   await page.locator('input[name="tb_prior_Pul"]').check();
   assert(!(await page.locator('input[name="tb_prior_Unknown"]').isChecked()));
   await page.locator('[data-step="audio"]').click();
   await page.locator('#analyze-button').click();
   assert.equal(await page.locator('#age').inputValue(),'42');
   await page.screenshot({path:path.join(OUT,`preview-${width}-form.png`)});
   await page.locator('#questionnaire-button').click();
   await page.locator('#result-panel').waitFor({state:'visible'});
   assert.match(await page.locator('#result-tag').innerText(),/FIKTIF/);
   assert.match(await page.locator('.next-step').innerText(),/dokter\/Puskesmas/);
   await fits();await page.screenshot({path:path.join(OUT,`preview-${width}-result.png`)});
   await page.locator('[data-preview="negative"]').click();
   assert.match(await page.locator('.result-box').innerText(),/Skrining negatif/);
   assert.match(await page.locator('.next-step').innerText(),/dokter\/Puskesmas/);
   const download=page.waitForEvent('download');await page.locator('#download-result').click();
   assert.match((await download).suggestedFilename(),/SIMULASI/);
   await page.locator('#exit-simulation').click();
   assert(await page.locator('#simulation-banner').isHidden());
   assert.equal(await page.locator('#bpm').innerText(),'—');
   assert.equal(await page.locator('#height-unknown').isChecked(),false);
   assert.equal(predictions,0,'UI-only preview must never call the model API');
   assert.deepEqual(errors,[]);
   await context.close();
  }
  const context=await browser.newContext({viewport:{width:390,height:844},reducedMotion:'reduce'});
  const page=await context.newPage();await page.goto(BASE);
  assert.equal(await page.locator('.panel').first().evaluate(e=>getComputedStyle(e).animationName),'none');
  await page.locator('.hero-foot a[href="#check"]').click();
  assert(await page.locator('#pulse-panel').isVisible());await context.close();
  console.log('TEST DONE');
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
