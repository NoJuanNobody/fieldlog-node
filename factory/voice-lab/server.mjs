import http from 'node:http'
import {readFileSync,mkdtempSync,rmSync} from 'node:fs'
import {tmpdir,homedir} from 'node:os'
import {randomUUID} from 'node:crypto'
import {parseEnv,promisify} from 'node:util'
import {execFile} from 'node:child_process'
import WebSocket from 'ws'
const exec=promisify(execFile), home=homedir()
const key=parseEnv(readFileSync(home+'/.config/fieldlog/env','utf8')).OPENAI_API_KEY
if(!key)throw Error('Missing FieldLog key')
const headers={Authorization:'Bearer '+key}
const instructions='You are FieldLog, a voice assistant. Respond to the user in at most two short sentences. No external tools are available. Never claim to perform actions.'
async function api(path,body){
 const form=body instanceof FormData
 const r=await fetch('https://api.openai.com/v1/'+path,{method:'POST',headers:form?headers:{...headers,'Content-Type':'application/json'},body:form?body:JSON.stringify(body),signal:AbortSignal.timeout(30000)})
 if(!r.ok)throw Error(path+' returned '+r.status)
 return r.json()
}
export async function render(text){
 const folder=mkdtempSync(tmpdir()+'/fieldlog-'),file=folder+'/reply.wav'
 try{
  await exec(home+'/.local/bin/kokoro-say',['-o',file,'--',text],{timeout:45000})
  return readFileSync(file).toString('base64')
 }finally{rmSync(folder,{recursive:true,force:true})}
}
function wave(pcm){
 const b=Buffer.alloc(44)
 b.write('RIFF');b.writeUInt32LE(36+pcm.length,4);b.write('WAVEfmt ',8);b.writeUInt32LE(16,16)
 b.writeUInt16LE(1,20);b.writeUInt16LE(1,22);b.writeUInt32LE(24000,24);b.writeUInt32LE(48000,28);b.writeUInt16LE(2,32);b.writeUInt16LE(16,34);b.write('data',36);b.writeUInt32LE(pcm.length,40)
 return Buffer.concat([b,pcm]).toString('base64')
}
async function mini(pcm){
 let prompt=pcm
 if(Buffer.isBuffer(pcm)){
  const form=new FormData()
  form.set('file',new Blob([Buffer.from(wave(pcm),'base64')],{type:'audio/wav'}),'input.wav')
  form.set('model','gpt-4o-mini-transcribe')
  prompt=(await api('audio/transcriptions',form)).text
 }
 if(!prompt?.trim())throw Error('No speech detected')
 const r=await api('chat/completions',{model:'gpt-4o-mini',messages:[{role:'system',content:instructions},{role:'user',content:prompt}],max_tokens:128})
 const text=r.choices[0].message.content
 const cost=(r.usage.prompt_tokens*.15+r.usage.completion_tokens*.6)/1e6+(Buffer.isBuffer(pcm)?pcm.length/48000*.003/60:0)
 try{return {prompt,text,cost,audio:await render(text)}}catch{return {prompt,text,cost,warning:'Local speech failed'}}
}
function realtime(input){
 return new Promise((resolve,reject)=>{
 const ws=new WebSocket('wss://api.openai.com/v1/realtime?model=gpt-realtime',{headers})
 const timer=setTimeout(()=>end(Error('Realtime timed out')),45000)
 let done=false,text='',audio=[],started=false
 function end(err,result){if(done)return;done=true;clearTimeout(timer);ws.close();if(err)reject(err);else resolve(result)}
 const send=x=>ws.send(JSON.stringify(x))
 ws.on('error',()=>end(Error('Realtime connection failed')))
 ws.on('close',()=>end(Error('Realtime disconnected')))
 ws.on('open',()=>send({type:'session.update',session:{type:'realtime',instructions,max_output_tokens:256,audio:{input:{turn_detection:null},output:{voice:'marin'}}}}))
 ws.on('message',raw=>{
 const m=JSON.parse(raw)
 if(m.type==='error')return end(Error(m.error.code||'Realtime error'))
 if(m.type==='session.updated'&&!started){
  started=true
  if(typeof input==='string')send({type:'conversation.item.create',item:{type:'message',role:'user',content:[{type:'input_text',text:input}]}})
  else{
   send({type:'input_audio_buffer.append',audio:input.toString('base64')})
   send({type:'input_audio_buffer.commit'})
  }
  send({type:'response.create'})
 }
 if(m.type==='response.output_audio.delta')audio.push(Buffer.from(m.delta,'base64'))
 if(m.type==='response.output_audio_transcript.delta')text+=m.delta
 if(m.type==='response.done'){
  if(!audio.length)return end(Error(m.response.status_details?.error?.code||'No voice response'))
  const u=m.response.usage,i=u.input_token_details,o=u.output_token_details
  const cost=(i.audio_tokens*32+i.text_tokens*4+o.audio_tokens*64+o.text_tokens*16)/1e6
  end(null,{text,cost,audio:wave(Buffer.concat(audio)),warning:m.response.status==='completed'?'':'Reply cut short'})
 }
 })
 })
}
const token=randomUUID(),host='127.0.0.1:48723',origin='http://'+host
let busy=false
if(process.argv[1]?.endsWith('server.mjs'))http.createServer(async(req,res)=>{
 const fail=(code,msg)=>{res.writeHead(code);res.end(msg)}
 res.setHeader('Cache-Control','no-store');res.setHeader('X-Frame-Options','DENY')
 if(req.headers.host!==host)return fail(403,'Forbidden')
 if(req.method==='GET'&&req.url==='/'){res.setHeader('Content-Type','text/html; charset=utf-8');return res.end(readFileSync(new URL('index.html',import.meta.url)))}
 if(req.method!=='POST'||req.headers.origin!==origin||req.headers.authorization!==token||!['/a','/b'].includes(req.url))return fail(403,'Forbidden')
 if(busy)return fail(429,'Another trial is running')
 busy=true
 try{
  let body=''
  for await(const chunk of req){body+=chunk;if(body.length>1500000)throw Error('Clip too long')}
  const d=JSON.parse(body), input=d.audio?Buffer.from(d.audio,'base64'):d.text?.trim()
  if(!input||input.length>(typeof input==='string'?600:960000)||Buffer.isBuffer(input)&&input.length<9600)throw Error('Use 0.2–20 seconds or up to 600 characters')
  res.end(JSON.stringify(await (req.url==='/a'?realtime:mini)(input)))
 }catch(e){fail(400,e.message.replaceAll(key,'[hidden]'))}finally{busy=false}
}).listen(48723,'127.0.0.1',()=>{console.log('Voice Lab ready');execFile('open',[origin+'/#'+token])})
