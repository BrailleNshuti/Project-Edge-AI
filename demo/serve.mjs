// Local, synthetic demonstration only. No training data, model weights, real
// inference, external requests or vendor libraries. Node.js >= 20; no packages.
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
const WEB = fileURLToPath(new URL('../web_app/', import.meta.url));
const labels = ['Angry','Fear','Happy','Sad','Surprise','Neutral'];
const shards = {
  blazeface: ['group1-shard1of1.bin'], age_gender: ['group1-shard1of1.bin'],
  expression_wide: ['group1-shard1of3.bin','group1-shard2of3.bin','group1-shard3of3.bin'],
  expression_scratch: ['group1-shard1of2.bin','group1-shard2of2.bin'],
};
// A 1x1 synthetic PNG placeholder, not a photograph.
const icon = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/r5kAAAAASUVORK5CYII=','base64');
const tfMock = String.raw`
window.EDGE_AI_MOCK_MODE=true;
let outstanding=0;
const tensor=(values=[1])=>{outstanding++; return {data:async()=>values,dispose(){outstanding--;},toFloat(){return this},div(){return this},sub(){return this},expandDims(){return this}}};
const fetchFixture=async(url)=>{const a=await fetch(url);if(!a.ok)throw Error('fixture '+a.status);const obj=await a.json();if(obj.synthetic!==true)throw Error('Not a synthetic fixture');for(const shard of obj.shards){const response=await fetch(new URL(shard,new URL(url,location.href)));if(!response.ok)throw Error('fixture shard '+response.status);await response.arrayBuffer();}};
window.tf={setBackend:async()=>true, ready:async()=>{},getBackend:()=>"synthetic",tidy:fn=>fn(),browser:{fromPixels:()=>tensor()},image:{rgbToGrayscale:x=>x},loadLayersModel:async url=>{await fetchFixture(url);return {predict:()=>url.includes('age_gender')?[tensor([41]),tensor([.1])]:tensor([0,0,1,0,0,0])}}};
window.mockOwnedTensorCount=()=>outstanding;
// Generated non-face graphics and fictional labels. Demonstrates the exact file-input
// workflow without collecting or requiring a photo of a person.
window.addEventListener('DOMContentLoaded',()=>{
  const panel=document.createElement('section'); panel.setAttribute('role','status');
  panel.style.cssText='max-width:760px;margin:12px auto;padding:16px;border:3px solid #9a3412;background:#fff2dc;color:#431407;border-radius:12px';
  panel.innerHTML='<strong>SYNTHETIC DEMO — no trained models or real predictions</strong><p>All outputs are fixed fictional values. This demonstrates local UI, validation, CSV export and offline caching only. Use generated tiles instead of photos of people.</p><button id="mockAnalyze">Generated Analyze image</button> <button id="mockBenchmark">Generated Benchmark image</button> <button id="mockEvaluate">Generated Evaluation set</button>';
  document.body.prepend(panel);
  const make=async(n)=>{const c=document.createElement('canvas');c.width=64;c.height=64;const ctx=c.getContext('2d');ctx.fillStyle=n===1?'#e59255':'#5a93aa';ctx.fillRect(0,0,64,64);ctx.fillStyle='#fff';ctx.fillRect(12,12,24,24);return new File([await new Promise(r=>c.toBlob(r))], 'synthetic-'+n+'.png',{type:'image/png'});};
  const select=(id,files)=>{const dt=new DataTransfer();files.forEach(f=>dt.items.add(f));const input=document.getElementById(id);input.files=dt.files;input.dispatchEvent(new Event('change'));};
  const ready=async()=>{for(let i=0;i<100;i++){if(!document.getElementById('analyzeFileInput').disabled)return true;await new Promise(r=>setTimeout(r,50));}return false;};
  const go=tab=>document.querySelector('[data-tab='+tab+']').click();
  document.getElementById('mockAnalyze').onclick=async()=>{if(!await ready())return;go('analyze');select('analyzeFileInput',[await make(1)]);};
  document.getElementById('mockBenchmark').onclick=async()=>{if(!await ready())return;go('benchmark');select('benchmarkFileInput',[await make(1)]);};
  document.getElementById('mockEvaluate').onclick=async()=>{if(!await ready())return;go('evaluate');select('labelsInput',[new File(['filename,age_group,gender,expression\r\nsynthetic-1.png,adult,Male,Happy\r\nsynthetic-2.png,elderly,Female,Sad\r\n'],'synthetic-labels.csv')]);if(!await ready())return;select('photosInput',[await make(1),await make(2)]);};
});`;
const faceMock = `window.blazeface={load:async({modelUrl})=>{await fetchFixture(modelUrl);return {estimateFaces:async()=>[{topLeft:[1,1],bottomRight:[8,8]}]};}};`;
const staticFiles=new Map([['index.html','text/html'],['app.js','text/javascript'],['sw.js','text/javascript'],['style.css','text/css'],['manifest.json','application/json']]);
export function createMockServer({version='v1',missing=null}={}) {
  return createServer(async(req,res)=>{
    const requestUrl=new URL(req.url,'http://127.0.0.1'); if(requestUrl.pathname==='/'&&req.method==='GET'){res.writeHead(302,{Location:'/synthetic-demo/'});res.end();return;} if(!requestUrl.pathname.startsWith('/synthetic-demo/')){res.writeHead(404);res.end('Not found');return;} const name=requestUrl.pathname.slice('/synthetic-demo/'.length)||'index.html';
    let body,type='text/plain';
    try {
      if(req.method!=='GET' || name===missing){res.writeHead(404);res.end('Not found');return;}
      if(staticFiles.has(name)){body=await readFile(path.join(WEB,name));type=staticFiles.get(name);if(name==='sw.js')body=String(body).replace('"v28"',JSON.stringify(version)).replaceAll('edge-ai-','edge-ai-synthetic-');}
      else if(name==='lib/tf.min.js'){body=tfMock;type='text/javascript';}
      else if(name==='lib/blazeface.min.js'){body=faceMock;type='text/javascript';}
      else if(name==='models/emotion_labels.json'){body=JSON.stringify(labels);type='application/json';}
      else if(/^icon-(180|192|512)\.png$/.test(name)){body=icon;type='image/png';}
      else if(name.startsWith('models/')){
        const [,model,file,...rest]=name.split('/');if(rest.length||!Object.hasOwn(shards,model))throw Error('Unknown fixture');
        if(file==='model.json'){body=JSON.stringify({synthetic:true,shards:shards[model]});type='application/json';}
        else if(shards[model].includes(file)){body='SYNTHETIC PLACEHOLDER — NO WEIGHTS';type='application/octet-stream';}
        else throw Error('Unknown fixture');
      } else throw Error('Unknown path');
      res.writeHead(200,{'Content-Type':type,'Cache-Control':'no-cache','X-Content-Type-Options':'nosniff'});res.end(body);
    } catch {res.writeHead(404);res.end('Not found');}
  });
}
if(process.argv[1] && path.resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const port=Number(process.argv[2]??8788);if(!Number.isInteger(port)||port<0||port>65535)throw Error('Invalid port');
  const server=createMockServer();server.listen(port,'127.0.0.1',()=>console.log(`Synthetic Edge AI demo: http://127.0.0.1:${server.address().port}/synthetic-demo/ — no trained models.`));
}
