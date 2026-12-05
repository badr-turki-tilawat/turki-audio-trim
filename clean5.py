import json,os,sys,time,subprocess,urllib.request
import clean as C
from faster_whisper import WhisperModel
KB=('كبر','كبار','اكبر','اكبار')
SMW=('سمع','سبيع','سميع','سمعا','سمعه')
def tailcut(W,dur):
    t=[w[2] for w in W];best=None
    for k in range(len(t)):
        if W[k][0]<dur-16: continue
        cue=False
        if any(x in t[k] for x in KB): cue=True
        elif t[k]=='لمن' and k>0 and (t[k-1] in SMW or t[k-1]=='الله'): cue=True
        elif t[k]=='ربنا' and k+1<len(t) and t[k+1] in('لك','ولك','ولاك'): cue=True
        elif t[k] in SMW and k+1<len(t) and t[k+1] in('الله','لمن'): cue=True
        if cue:
            s=k
            while s>0 and t[s-1] in('الله','سمع','سبيع','سميع','لمن') and W[k][0]-W[s-1][0]<4: s-=1
            best=W[s][0] if best is None else min(best,W[s][0])
    return best
FS2=set(C.FS)|{'العالمين','رب','لله'}
def floose(W):
    t=[w[2] for w in W];pos=[];last=-99
    for k in range(len(t)):
        if t[k] in('الحمد','الحبد','الحد','الحب','الحمل','الحمت') and sum(1 for j in range(k,min(len(t),k+14)) if t[j] in FS2)>=4 and W[k][0]-last>30:
            pos.append(W[k][0]);last=W[k][0]
    return pos
def tasl(W):
    t=[w[2] for w in W];out=[]
    for k in range(len(t)-2):
        if t[k]=='السلام' and t[k+1] in('عليكم','عليك') and t[k+2].startswith('ورحم'):
            e=k+2
            while e+1<len(t) and t[e+1] in('الله','وبركاته','وبركات') : e+=1
            out.append((max(0,W[k][0]-0.15),W[e][1]+0.15,'tasleem'))
    return out
def run(m,job,outdir,metadir):
    id_=job['id'];cur=f'/tmp/c_{id_}.mp3'
    urllib.request.urlretrieve(job.get('url') or f'https://raw.githubusercontent.com/badr-turki-tilawat/turki-audio-trim/main/audio/{id_}.mp3',cur)
    log=[];W=None;d=C.dur(cur)
    for it in range(4):
        wav=f'/tmp/c_{id_}.wav';subprocess.run(['ffmpeg','-v','error','-y','-i',cur,'-ac','1','-ar','16000',wav],check=True)
        W=C.trans(m,wav);os.remove(wav);d=C.dur(cur)
        sp=sorted(C.spans(W)+tasl(W));tc=tailcut(W,d);fp=floose(W)
        if not sp and tc is None: break
        if tc is not None:
            sp=[s for s in sp if s[0]<tc-0.1]; keepend=tc-0.12
        else: keepend=d
        log.append([[round(a,1),round(b,1),x] for a,b,x in sp]+([['tail',round(tc,1)]] if tc is not None else []))
        nxt=f'/tmp/c_{id_}_{it}.mp3';C.cutspans(cur,nxt,sp,keepend);os.replace(nxt,cur)
    t=[w[2] for w in W];d=C.dur(cur);fp=floose(W)
    meta={'id':id_,'iters':len(log),'removed':log,'fpos':[round(x) for x in fp],'v_head':' '.join(t[:6]),'v_tail':' '.join(t[-6:]),'dur':round(d,1),'left':len(C.spans(W))+len(tasl(W)),'tailcue':tailcut(W,d) is not None}
    meta['ok']=(meta['left']==0 and not meta['tailcue'] and True)
    meta['changed']=len(log)>0
    os.makedirs(outdir,exist_ok=True)
    if log: os.replace(cur,f'{outdir}/{id_}.mp3')
    else: os.remove(cur)
    json.dump(meta,open(f'{metadir}/{id_}.json','w'),ensure_ascii=False)
    return meta
if __name__=='__main__':
    jobs=json.load(open(sys.argv[1]));k=int(sys.argv[2]);n=int(sys.argv[3]);outdir=sys.argv[4];metadir=sys.argv[5]
    os.makedirs(metadir,exist_ok=True)
    m=WhisperModel('small',device='cpu',compute_type='int8',cpu_threads=int(os.environ.get('THREADS','2')))
    for i,j in enumerate(jobs):
        if i%n!=k: continue
        t=time.time()
        try:
            r=run(m,j,outdir,metadir);print(j['id'],r['ok'],r['iters'],r['left'],r['fpos'],r['dur'],round(time.time()-t),flush=True)
        except Exception as e: print('ERR',j['id'],repr(e)[:200],flush=True)
