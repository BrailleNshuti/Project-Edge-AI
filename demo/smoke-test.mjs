// Actual local browser smoke test with synthetic fixtures only. Set EDGE_BROWSER to
// the absolute path of a Chromium browser if the Windows Edge default is unavailable.
import { createMockServer } from './serve.mjs';
import { readFile,mkdtemp,rm,realpath } from 'node:fs/promises';
import { spawn } from 'node:child_process';
import { tmpdir } from 'node:os';
import path from 'node:path';
import assert from 'node:assert/strict';
const profile=await mkdtemp(path.join(tmpdir(),'edge-ai-synthetic-demo-'));
const executable=process.env.EDGE_BROWSER || 'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe';
let server=createMockServer(),browser,ws;
const delay=ms=>new Promise(r=>setTimeout(r,ms));
async function until(fn,label,ms=20000){const t=Date.now();let error;while(Date.now()-t<ms){try{let v=await fn();if(v)return v;}catch(e){error=e;}await delay(150);}throw Error(label+' timed out: '+error);}
const pending=new Map();let seq=0;
try {
 await new Promise((resolve,reject)=>{server.once('error',reject);server.listen(0,'127.0.0.1',resolve);});
 const base=`http://127.0.0.1:${server.address().port}/synthetic-demo/`;
 assert.equal((await fetch(base+'README.md')).status,404);assert.equal((await fetch(base+'models/age_gender/group1-shard1of1.bin')).status,200);assert.match(await (await fetch(base+'models/age_gender/group1-shard1of1.bin')).text(),/NO WEIGHTS/);
 browser=spawn(executable,['--headless=new','--remote-debugging-port=0',`--user-data-dir=${profile}`,'--no-first-run','--disable-background-networking','--disable-component-update','--disable-sync','about:blank'],{stdio:'ignore',windowsHide:true});
 const active=await until(async()=>readFile(path.join(profile,'DevToolsActivePort'),'utf8'),'debug port');const dp=active.split(/\r?\n/)[0];
 const targets=await (await fetch(`http://127.0.0.1:${dp}/json/list`)).json();const page=targets.find(t=>t.type==='page');ws=new WebSocket(page.webSocketDebuggerUrl);await new Promise((resolve,reject)=>{ws.addEventListener('open',resolve,{once:true});ws.addEventListener('error',reject,{once:true});});
 ws.addEventListener('message',e=>{const m=JSON.parse(e.data);if(m.id && pending.has(m.id)){const {resolve,reject}=pending.get(m.id);pending.delete(m.id);m.error?reject(Error(JSON.stringify(m.error))):resolve(m.result);}});
 function cmd(method,params={}){return new Promise((resolve,reject)=>{const id=++seq;pending.set(id,{resolve,reject});ws.send(JSON.stringify({id,method,params}));});}
 async function ev(expression){const r=await cmd('Runtime.evaluate',{expression,awaitPromise:true,returnByValue:true});if(r.exceptionDetails)throw Error(r.exceptionDetails.exception?.description||r.exceptionDetails.text);return r.result.value;}
 const ready=`document.getElementById('modelStatus')?.textContent.includes('Synthetic fixtures loaded') && !!navigator.serviceWorker.controller`;
 await cmd('Page.enable');await cmd('Page.navigate',{url:base});await until(()=>ev(ready),'ready');assert.equal(await ev('window.EDGE_AI_MOCK_MODE'),true);assert.equal(await ev('caches.keys().then(k=>k.includes("edge-ai-synthetic-v1")&&!k.includes("edge-ai-v28"))'),true);assert.match(await ev('document.body.innerText'),/SYNTHETIC DEMO/);console.log('PASS local explicit synthetic installation; no actual model weights');
 await ev(`document.getElementById('mockAnalyze').click()`);await until(()=>ev(`document.getElementById('analyzeResult').textContent.includes('SIMULATED OUTPUT')`),'Analyze');assert.equal(await ev('mockOwnedTensorCount()'),0);console.log('PASS generated Analyze tile and obvious simulated result');
 await ev(`document.getElementById('mockBenchmark').click()`);await until(()=>ev(`!document.getElementById('runBenchmarkBtn').disabled`),'Benchmark image');await ev(`document.getElementById('runBenchmarkBtn').click()`);await until(()=>ev(`document.getElementById('benchmarkResult').textContent.includes('SYNTHETIC UI timing')`),'Benchmark result');assert.match(await ev(`document.getElementById('benchmarkResult').textContent`),/Passes: 15/);console.log('PASS generated 15-pass Benchmark, explicitly fake timing');
 await ev(`document.getElementById('mockEvaluate').click()`);await until(()=>ev(`!document.getElementById('runEvaluateBtn').disabled`),'Evaluate inputs');await ev(`document.getElementById('runEvaluateBtn').click()`);await until(()=>ev(`!document.getElementById('downloadResultsLink').hidden`),'Evaluate results');assert.match(await ev(`document.getElementById('evaluateResult').textContent`),/SYNTHETIC metrics/);assert.equal(await ev(`document.getElementById('downloadResultsLink').download`),'synthetic-results.csv');const csv=await ev(`fetch(document.getElementById('downloadResultsLink').href).then(r=>r.text())`);assert.match(csv,/synthetic-1.png,adult,adult,Male,Male,Happy,Happy/);assert.match(csv,/synthetic-2.png,elderly,adult,Female,Male,Sad,Happy/);console.log('PASS two generated Evaluate tiles, fictional labels and explicitly named synthetic CSV');
 await new Promise(r=>server.close(r));server=null;
 for(let i=1;i<=2;i++){await cmd('Page.reload',{ignoreCache:false});await delay(400);await until(()=>ev(ready),'offline reload');console.log('PASS offline reload '+i);}
 await ev(`document.getElementById('mockAnalyze').click()`);await until(()=>ev(`document.getElementById('analyzeResult').textContent.includes('SIMULATED OUTPUT')`),'offline Analyze');console.log('PASS actual demo UI after network stopped');
} finally {
 if(ws){try{ws.send(JSON.stringify({id:++seq,method:'Browser.close'}));await delay(900);}catch{}ws.close();}
 if(server)await new Promise(r=>server.close(r));if(browser)browser.kill();
 try{const resolved=await realpath(profile);const base=await realpath(tmpdir());if(path.dirname(resolved)!==base||!path.basename(resolved).startsWith("edge-ai-synthetic-demo-"))throw Error("Unexpected disposable profile path");await rm(resolved,{recursive:true,force:true,maxRetries:3,retryDelay:500});}catch{console.warn('Disposable synthetic browser profile could not be removed:',profile);}
}
