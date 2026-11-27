/* Real-model browser path. Fixtures and simulated devices prove mechanics, not clinical accuracy. */
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path'),os=require('node:os');
let pw;try{pw=require('playwright');}catch{pw=require(path.join(os.homedir(),'.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright'));}
const BASE=process.env.BASE_URL||'https://localhost:8443';
const hosted=process.env.TBCATCH_E2E_HOSTED==='1';
const OUT=path.resolve(__dirname,'../test-results'),fixture=path.join(__dirname,'cough_example.wav'),cameraFixture=path.join(OUT,'synthetic-72bpm.y4m');
fs.mkdirSync(OUT,{recursive:true});
if(!fs.existsSync(fixture))throw Error(`Authorized local cough fixture unavailable: ${fixture}. Restore it with prototype/prepare_demo.py.`);
if(!fs.existsSync(cameraFixture))throw Error(`Synthetic camera fixture unavailable: run prototype/tests/make_camera_fixture.py`);
const wait=ms=>new Promise(r=>setTimeout(r,ms));

(async()=>{
 const browser=await pw.chromium.launch({channel:'chrome',headless:true,args:['--use-fake-ui-for-media-stream','--use-fake-device-for-media-stream',`--use-file-for-fake-video-capture=${cameraFixture}`]});
 const context=await browser.newContext({ignoreHTTPSErrors:!hosted,acceptDownloads:true,viewport:{width:390,height:844}});
 const page=await context.newPage(),errors=[];let requests=0;
 page.on('pageerror',e=>errors.push(e.message));
 page.on('request',r=>{if(r.url().endsWith('/api/analyze'))requests++;});
 try{
  await page.goto(BASE);
  const token=await page.locator('meta[name="api-key"]').getAttribute('content');
  assert.equal(token==='__API_TOKEN__',hosted,'Hosted mode must use the unmodified static token placeholder');
  if(hosted){
   const anonymous=await pw.request.newContext();
   assert.equal((await anonymous.get(BASE+'/api/health')).status(),200);
   assert.equal((await anonymous.get(BASE+'/api/demo')).status(),200);
   await anonymous.dispose();
   await page.goto(BASE+'/#check');
   assert(page.url().startsWith(BASE+'/#check'),'A public visitor must enter without an access-code redirect');
  }else await page.goto(BASE+'/#check');
  const begun=Date.now();while(true){
   const state=await (await context.request.get(BASE+'/api/health')).json();
   if(state.error)throw Error(`Model unavailable: ${state.error}`);
   if(state.ready)break;
   if(Date.now()-begun>120000)throw Error('Model unavailable after readiness timeout');
   await wait(1000);
  }
  await page.locator('#demo-button').click();
  await page.waitForFunction(()=>!document.querySelector('#audio-preview').hidden);
  assert(await page.locator('#demo-banner').isVisible());
  assert.match(await page.locator('#audio-preview').getAttribute('src'),/^blob:/);
  await page.locator('#analyze-button').click();
  assert(await page.locator('#questionnaire-panel').isVisible());
  assert.equal(requests,0,'Opening the demo must not analyze before explicit submission');
  assert.equal(await page.locator('#age').inputValue(),'35');
  const demoResponse=page.waitForResponse(r=>r.url().endsWith('/api/analyze'),{timeout:180000});
  await page.locator('#questionnaire-button').click();
  const demoResult=await (await demoResponse).json();
  assert.equal(demoResult.demo,true);
  await page.locator('#new-check').click();
  await page.locator('.manual summary').click();
  requests=0;
  await page.locator('#manual-bpm').fill('78');
  await page.locator('#use-manual').click();
  await page.locator('#next-audio').click();
  await page.locator('#audio-upload').setInputFiles(fixture);
  await page.waitForFunction(()=>!document.querySelector('#audio-preview').hidden);
  await page.locator('#cough-confirm').check();
  await page.locator('#analyze-button').click();
  assert(await page.locator('#questionnaire-panel').isVisible());
  assert.equal(requests,0,'Moving to questionnaire must not run BEATs');
  await page.locator('#questionnaire-button').click();
  assert.equal(requests,0,'Incomplete form must not run inference');
  await page.locator('#age').fill('35');
  await page.locator('#sex').selectOption('0');
  await page.locator('#cough-days').fill('14');
  for(const radio of await page.locator('#questionnaire input[type="radio"][value="0"]').all())await radio.check();
  await page.locator('#height-unknown').check();
  await page.locator('#weight').fill('60');
  await page.locator('#temperature-unknown').check();
  let incoming=page.waitForResponse(r=>r.url().endsWith('/api/analyze'),{timeout:180000});
  await page.locator('#questionnaire-button').click();
  const response=await incoming,body=response.request().postDataJSON(),result=await response.json();
  assert.equal(response.status(),200,JSON.stringify(result));
  assert.equal(requests,1);
  assert.equal(body.stage,'questionnaire');
  assert.equal(Object.keys(body.clinical).length,15);
  assert.equal(body.clinical.height,null);
  assert.equal(body.clinical.temperature,null);
  assert.equal(body.clinical.weight,60);
  assert.equal(body.clinical.tb_prior_Pul,0);
  assert.equal(body.pulse.bpm,78);
  assert.equal(result.candidate,'full_blend_equal');
  assert.equal(result.threshold_policy,'sensitivity90');
  assert.match(result.model_version,/^full_blend_equal:fold0:[0-9a-f]{12}$/);
  assert(Number.isFinite(result.score)&&result.score>=0&&result.score<=1);
  assert.equal(result.category,result.score>=result.threshold?'research_screening_positive':'research_screening_negative');
  assert.match(await page.locator('.next-step').innerText(),/dokter\/Puskesmas/);
  assert.equal(await page.locator('.result-details').evaluate(e=>e.open),false);
  const headers=hosted?{Origin:BASE}:{Origin:BASE,'X-MVP-Key':token};
  const repeat=await context.request.post(BASE+'/api/analyze',{headers,data:body,timeout:180000});
  assert.equal(repeat.status(),200);
  const repeated=await repeat.json();assert.equal(repeated.raw_score,result.raw_score);assert.equal(repeated.score,result.score);
  const download=page.waitForEvent('download');await page.locator('#download-result').click();
  const file=await download,save=path.join(OUT,'model-summary.json');await file.saveAs(save);
  const summary=JSON.parse(fs.readFileSync(save));assert(!('audio' in summary));assert.equal(summary.candidate,'full_blend_equal');
  const scores={raw_score:result.raw_score,score:result.score,threshold:result.threshold,category:result.category,model_version:result.model_version};
  if(hosted){const local=JSON.parse(fs.readFileSync(path.join(OUT,'local-model-summary.json')));assert.equal(scores.model_version,local.model_version);assert.equal(scores.category,local.category);for(const field of ['raw_score','score','threshold'])assert(Math.abs(scores[field]-local[field])<=1e-5,`${field} differs from local model`);}
  else fs.writeFileSync(path.join(OUT,'local-model-summary.json'),JSON.stringify(scores));
  await page.locator('[data-step="questionnaire"]').click();
  await page.locator('#age').fill('36');
  assert(await page.locator('#download-result').evaluate(e=>e.hidden),'Editing answers must invalidate old result');
  await page.locator('#age').fill('35');
  incoming=page.waitForResponse(r=>r.url().endsWith('/api/analyze'),{timeout:180000});
  await page.locator('#questionnaire-button').click();
  assert.equal((await (await incoming).json()).score,result.score);
  if(hosted){
   const anonymous=await pw.request.newContext();
   assert.equal((await anonymous.post(BASE+'/api/analyze',{headers:{Origin:BASE},data:{}})).status(),400);
   await anonymous.dispose();
   assert.equal((await context.request.post(BASE+'/api/analyze',{headers:{...headers,Origin:'https://other.invalid'},data:{}})).status(),403);
  }else{
   assert.equal((await context.request.post(BASE+'/api/analyze',{headers:{Origin:BASE},data:{}})).status(),403);
   assert.equal((await context.request.post(BASE+'/api/analyze',{headers:{...headers,Origin:'https://other.invalid'},data:{}})).status(),403);
  }
  assert.equal((await context.request.post(BASE+'/api/analyze',{headers,data:{...body,stage:'initial'}})).status(),400);
  assert.equal((await context.request.post(BASE+'/api/analyze',{headers,data:{...body,clinical:{...body.clinical,tb_prior:1}}})).status(),400);
  assert.equal((await context.request.post(BASE+'/api/analyze',{headers,data:{...body,clinical:{...body.clinical,sex:true}}})).status(),400);
  const silence=Buffer.alloc(44+32000);silence.write('RIFF',0);silence.writeUInt32LE(silence.length-8,4);
  silence.write('WAVEfmt ',8);silence.writeUInt32LE(16,16);silence.writeUInt16LE(1,20);silence.writeUInt16LE(1,22);
  silence.writeUInt32LE(16000,24);silence.writeUInt32LE(32000,28);silence.writeUInt16LE(2,32);silence.writeUInt16LE(16,34);
  silence.write('data',36);silence.writeUInt32LE(32000,40);
  assert.equal((await context.request.post(BASE+'/api/analyze',{headers,data:{...body,audio:silence.toString('base64')}})).status(),400);
  assert.equal((await context.request.get(BASE+'/research/.local/models/active_full/bundle.joblib')).status(),404);
  assert.equal((await context.request.get(BASE+'/api/health',{headers:{Host:'untrusted.invalid'}})).status(),421);
  await page.locator('#new-check').click();
  assert.equal(await page.locator('#bpm').textContent(),'—');
  assert.equal(await page.locator('#age').inputValue(),'');
  assert.equal(await page.locator('#height-unknown').isChecked(),false);
  assert.equal(await page.evaluate(()=>localStorage.length),0);
  assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  await page.locator('#start-pulse').click();
  await page.waitForFunction(()=>document.querySelector('#pulse-progress').value>0,{timeout:15000});
  assert(await page.locator('#stop-pulse').isVisible(),'Synthetic camera must enter active acquisition');
  await page.locator('#stop-pulse').click();
  assert(await page.locator('#start-pulse').isVisible(),'Stopping camera must restore start control');
  assert.deepEqual(errors,[]);
  console.log('TEST DONE');
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
