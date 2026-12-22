import{pipeline,TextStreamer}from"https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.2";
let g,gm;
onmessage=async({data})=>{try{
  if(!g||gm!==data.model){
    postMessage({s:"Paso 1 de 3: descargando o leyendo el modelo…"});
    g=await pipeline("text-generation",data.model,{dtype:data.dtype,device:"wasm",progress_callback:p=>{
      if(p.status==="progress"&&p.file.endsWith(".onnx"))postMessage({s:p.progress<100?"Paso 1 de 3: modelo "+Math.round(p.progress)+"%":"Paso 2 de 3: preparando el modelo en memoria…"})}});
    gm=data.model;
  }
  if(!data.messages)return postMessage({r:"ok"});
  postMessage({s:"Paso 3 de 3: pensando…"});
  let t="";
  const streamer=new TextStreamer(g.tokenizer,{skip_prompt:true,skip_special_tokens:true,callback_function:x=>{t+=x;postMessage({t})}});
  const o=await g(data.messages,{max_new_tokens:60,do_sample:true,temperature:0.7,repetition_penalty:1.15,streamer});
  postMessage({r:o[0].generated_text.at(-1).content.trim()});
}catch(e){postMessage({e:String(e.message||e)})}};
