"""Minimal OpenAI-compatible chat client (urllib only; the project venv has no requests/openai).
Works against the local small-model server, Modal vLLM, Ollama or LM Studio. Images are attached as
PNG data URLs. Every call returns the raw reply plus usage and latency so transcripts can be audited.
"""
import base64,json,struct,time,urllib.request,zlib
import numpy as np

def png_bytes(rgb):
    """Encode an HxWx3 uint8 array as PNG without PIL."""
    rgb=np.ascontiguousarray(rgb,dtype=np.uint8);h,w,_=rgb.shape
    raw=b''.join(b'\x00'+rgb[y].tobytes() for y in range(h))
    def chunk(tag,data):return struct.pack('>I',len(data))+tag+data+struct.pack('>I',zlib.crc32(tag+data)&0xffffffff)
    return b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',w,h,8,2,0,0,0))+chunk(b'IDAT',zlib.compress(raw,9))+chunk(b'IEND',b'')

def image_part(rgb):return dict(type='image_url',image_url=dict(url='data:image/png;base64,'+base64.b64encode(png_bytes(rgb)).decode()))

class ChatClient:
    def __init__(self,base_url,model,api_key=None,timeout=120,retries=3):
        self.base_url=base_url.rstrip('/');self.model=model;self.api_key=api_key;self.timeout=timeout;self.retries=retries;self.calls=0;self.prompt_tokens=0;self.completion_tokens=0
    def chat(self,messages,max_tokens=12,temperature=0.0,seed=0):
        body=json.dumps(dict(model=self.model,messages=messages,max_tokens=max_tokens,temperature=temperature,seed=seed)).encode()
        headers={'Content-Type':'application/json'}
        if self.api_key:headers['Authorization']=f'Bearer {self.api_key}'
        err=None
        for attempt in range(self.retries):
            t0=time.time()
            try:
                req=urllib.request.Request(self.base_url+'/v1/chat/completions',data=body,headers=headers,method='POST')
                with urllib.request.urlopen(req,timeout=self.timeout) as r:out=json.loads(r.read())
                text=out['choices'][0]['message']['content'] or '';usage=out.get('usage') or {}
                self.calls+=1;self.prompt_tokens+=int(usage.get('prompt_tokens',0));self.completion_tokens+=int(usage.get('completion_tokens',0))
                return dict(text=text,usage=usage,seconds=time.time()-t0,model=out.get('model',self.model),attempt=attempt)
            except Exception as e:
                err=e;time.sleep(2*(attempt+1))
        raise RuntimeError(f'chat failed after {self.retries} attempts: {err}')
    def totals(self):return dict(calls=self.calls,prompt_tokens=self.prompt_tokens,completion_tokens=self.completion_tokens)

class ClaudeClient:
    """Same chat() contract as ChatClient, through the official Anthropic SDK. The benchmark asks for one
    action name per call, so thinking is kept at the lowest effort and max_tokens stays small. Credentials
    come from the environment (ANTHROPIC_API_KEY); nothing is read from the repo."""
    base_url='anthropic'
    def __init__(self,model='claude-haiku-5-5',timeout=60,retries=3,client=None):
        import anthropic
        self.model=model;self.retries=retries;self.calls=0;self.prompt_tokens=0;self.completion_tokens=0
        self.client=client or anthropic.Anthropic(timeout=timeout,max_retries=retries)
    @staticmethod
    def convert(messages):
        """OpenAI-style messages -> (system, anthropic messages). Image parts become base64 image blocks."""
        system=[];out=[]
        for m in messages:
            if m['role']=='system':system.append(m['content']);continue
            c=m['content']
            if isinstance(c,str):out.append(dict(role=m['role'],content=c));continue
            blocks=[]
            for part in c:
                if part['type']=='text':blocks.append(dict(type='text',text=part['text']))
                else:
                    url=part['image_url']['url'];media,data=url.split(';base64,');blocks.append(dict(type='image',source=dict(type='base64',media_type=media[len('data:'):],data=data)))
            out.append(dict(role=m['role'],content=blocks))
        return '\n'.join(system),out
    def chat(self,messages,max_tokens=12,temperature=0.0,seed=0):
        system,msgs=self.convert(messages);t0=time.time()
        r=self.client.messages.create(model=self.model,max_tokens=max(max_tokens,8),system=system,messages=msgs,output_config=dict(effort='low'))
        text=''.join(b.text for b in r.content if getattr(b,'type','')=='text') if r.stop_reason!='refusal' else ''
        usage=dict(prompt_tokens=int(r.usage.input_tokens),completion_tokens=int(r.usage.output_tokens),stop_reason=r.stop_reason)
        self.calls+=1;self.prompt_tokens+=usage['prompt_tokens'];self.completion_tokens+=usage['completion_tokens']
        return dict(text=text,usage=usage,seconds=time.time()-t0,model=r.model,attempt=0)
    def totals(self):return dict(calls=self.calls,prompt_tokens=self.prompt_tokens,completion_tokens=self.completion_tokens)
