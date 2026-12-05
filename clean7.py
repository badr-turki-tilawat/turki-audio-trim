import json,os,sys,time,subprocess,urllib.request
import numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import clean as C
from acou import env,clusters
P1="الله أكبر. سمع الله لمن حمده. ربنا ولك الحمد. السلام عليكم ورحمة الله."
CUE=('اكبر','كبر','كبار','اكبار','سمع','سمي','حميد','حمده','حمدة','سلام')
def asr_window(m,path,a,b):
    w=f'/tmp/w7_{os.getpid()}.wav'
    subprocess.run(['ffmpeg','-v','error','-y','-ss',f'{max(0,a-0.3):.2f}','-t',f'{b-a+0.6:.2f}','-i',path,'-ac','1','-ar','16000',w],check=True)
    seg,_=m.transcribe(w,language='ar',beam_size=5,initial_prompt=P1,condition_on_previous_text=False,word_timestamps=False)
    t=' '.join(C.norm(x.text) for x in seg)
    return t,any(c in t for c in CUE)
def plan(m,path):
    db=env(path);d=len(db)*0.05
    cl,fl,th=clusters(db,mingap=1.2,margin=10)
    n=len(cl);rem=[];log=[]
    keep=list(range(n))
    def gb(i): return cl[i][0]-(cl[i-1][1] if i>0 else 0) if i>0 else 99
    def ga(i): return (cl[i+1][0]-cl[i][1]) if i+1<n else 99
    dur=lambda i: cl[i][1]-cl[i][0]
    # tail pops
    popped=0
    while keep:
        i=keep[-1]
        if dur(i)<10 and i>0 and (cl[i][0]-cl[keep[-2]][1] if len(keep)>1 else 99)>=3.0:
            rem.append(i);keep.pop();popped+=1
        else: break
    if popped and keep:
        i=keep[-1]
        if dur(i)<9 and len(keep)>1:
            t,hit=asr_window(m,path,cl[i][0],cl[i][1])
            log.append(['tailcheck',round(cl[i][0],1),t[:40],hit])
            if hit: rem.append(i);keep.pop()
    # mid isolated short clusters
    for i in list(keep):
        if i==0 or i==n-1 or i not in keep: continue
        if dur(i)<9 and gb(i)>=3.0 and ga(i)>=3.0:
            t,hit=asr_window(m,path,cl[i][0],cl[i][1])
            log.append(['mid',round(cl[i][0],1),t[:40],hit])
            if hit: rem.append(i);keep.remove(i)
    return cl,rem,log,d
def run(m,job,outdir,metadir):
    id_=job['id'];cur=f'/tmp/c7_{id_}.mp3'
    urllib.request.urlretrieve(job.get('url') or f'https://raw.githubusercontent.com/badr-turki-tilawat/turki-audio-trim/main/audio/{id_}.mp3',cur)
    cl,rem,log,d=plan(m,cur)
    meta={'id':id_,'dur_in':round(d,1),'removed':[[round(cl[i][0],1),round(cl[i][1],1)] for i in sorted(rem)],'log':log,'changed':bool(rem)}
    if rem:
        sp=[]
        for i in sorted(rem):
            a,b=cl[i]
            if i==len(cl)-1 or all(j in rem for j in range(i,len(cl))): b=d+1
            sp.append((max(0,a-0.2),b+0.2,'x'))
        sp.sort()
        # merge tail: if any removed cluster is in trailing run, cut to end
        out=f'/tmp/c7o_{id_}.mp3'
        C.cutspans(cur,out,sp,C.dur(cur))
        # verify
        cl2,rem2,log2,d2=plan(m,out)
        meta['dur_out']=round(d2,1);meta['again']=len(rem2)
        meta['ok']=(len(rem2)==0)
        os.makedirs(outdir,exist_ok=True);os.replace(out,f'{outdir}/{id_}.mp3')
    else:
        meta['ok']=True
    os.remove(cur)
    json.dump(meta,open(f'{metadir}/{id_}.json','w'),ensure_ascii=False)
    return meta
if __name__=='__main__':
    from faster_whisper import WhisperModel
    jobs=json.load(open(sys.argv[1]));k=int(sys.argv[2]);n=int(sys.argv[3]);outdir=sys.argv[4];metadir=sys.argv[5]
    os.makedirs(metadir,exist_ok=True)
    m=WhisperModel('small',device='cpu',compute_type='int8',cpu_threads=int(os.environ.get('THREADS','2')))
    for i,j in enumerate(jobs):
        if i%n!=k: continue
        t=time.time()
        try:
            r=run(m,j,outdir,metadir);print(j['id'],r['ok'],r['changed'],r['removed'],r.get('dur_out'),round(time.time()-t),flush=True)
        except Exception as e: print('ERR',j['id'],repr(e)[:200],flush=True)
