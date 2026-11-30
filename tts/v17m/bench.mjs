import {createRequire} from 'node:module'
import fs from 'node:fs'
const base='/data/coding/lexide-tts-runs/'
const require=createRequire(base+'eng-decoder-v17-small/package.json')
const ort=require('onnxruntime-web')
ort.env.wasm.numThreads=1
const name=process.argv[2], folder=base+'eng-decoder-v17m-nonorm/wasm/'+name+'/'
const bin=path=>new Float32Array(Uint8Array.from(fs.readFileSync(path)).buffer)
const inputs={}
for(const [k,shape] of Object.entries({text:[1,165,192],cond:[1,165,3],style:[1,128],noise:[1,1,165*256]})){
 inputs[k]=new ort.Tensor('float32',bin(base+'eng-decoder-v17-small/pipeline/v16/matched/'+k+'.bin'),shape)
}
const reference=bin(folder+'native.bin')
let e=0,d=0
for(const stage of ['trunk','head','full']){
 const sess=await ort.InferenceSession.create(folder+stage+'.onnx',{executionProviders:['wasm']})
 const args=Object.fromEntries(sess.inputNames.map(k=>[k,inputs[k]]))
 for(let i=0;i<7;i++){
  const start=performance.now()
  // Same Box–Muller sequence as the v17 renderer timing, generated inside the timed region.
  if(stage!=='trunk'){
   let state=971
   function uniform(){state=(Math.imul(state,1664525)+1013904223)>>>0;return (state+.5)/4294967296}
   const noise=new Float32Array(165*256)
   for(let j=0;j<noise.length;j++)noise[j]=Math.sqrt(-2*Math.log(uniform()))*Math.cos(2*Math.PI*uniform())
   args.noise=new ort.Tensor('float32',noise,[1,1,noise.length])
  }
  const out=await sess.run(args)
  const elapsed=performance.now()-start
  if(stage==='trunk')inputs.x=out.x
  else if(i===0){
   e=0;d=0
   for(let j=0;j<reference.length;j++){e+=reference[j]**2;d+=(reference[j]-out.audio.data[j])**2}
   if(!(Math.sqrt(d/e)<.012))throw Error(name+' '+stage+' relative L2 '+Math.sqrt(d/e))
  }
  if(i>=2)console.log(JSON.stringify({name,stage,i,ms_per_s:elapsed/(165*256/24000),relative_l2:stage==='trunk'?null:Math.sqrt(d/e)}))
 }
 await sess.release()
}
