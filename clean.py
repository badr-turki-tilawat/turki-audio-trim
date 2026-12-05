import json,os,re,subprocess,sys,time,urllib.request
from faster_whisper import WhisperModel
def norm(w):
    w=re.sub(r'[\u064B-\u065F\u0670\u0640]','',w)
    w=re.sub('[إأآٱ]','ا',w);w=w.replace('ى','ي').replace('ة','ه')
    return re.sub(r'[^\u0621-\u064A]','',w)
FS=set('الرحمن الرحيم مالك يوم الدين اياك نعبد واياك نستعين اهدنا اهدن الصراط السراط المستقيم المغضوب العالمين رب الحمد بسم'.split())
def trans(m,wav):
    seg,_=m.transcribe(wav,language='ar',beam_size=1,condition_on_previous_text=False,word_timestamps=True)
    W=[]
    for s in seg:
        for x in (s.words or []):
            n=norm(x.word)
            if n: W.append((float(x.start),float(x.end),n))
    return W
def isk(w): return 'اكبر' in w or w in('الله','اللهم') or w in('اكبار',)
def issm(w): return w in('سمع','سميع','سبيع','سمعا') or w.startswith('لمن') or w.startswith('حمده') or w.startswith('حميد') or w=='لمنحمده' or w=='حمد'
KBS=('اكبر','اكبار','اكبرر')
def isakbar(x): return x in KBS
def spans(W):
    t=[w[2] for w in W];n=len(t);out=[];k=0
    return _filter(W,_merge(_spans(W)+_smspans(W)))
SMV=set('الله لمن حمده حميده الحميده حميدا نيم ربنا ولك ولاك الحمد حمد حمينه لمالحمده لمنحمده والحمد'.split())
SMX=('سمع','سنع','سبع','سميع','سبيع','سمعا')
def _smspans(W):
    t=[w[2] for w in W];n=len(t);out=[]
    for k in range(n-2):
        if t[k] in SMX and t[k+1]=='الله' and (t[k+2].startswith('لم') or t[k+2] in('نيم',)):
            e=k+2
            while e+1<n and W[e+1][0]-W[k][0]<6 and t[e+1] in SMV: e+=1
            out.append((max(0,W[k][0]-0.15),W[e][1]+0.15,'sami '+' '.join(t[k:e+1])))
    return out
def _merge(sp):
    out=[]
    for a,b,x in sorted(sp):
        if out and a<=out[-1][1]+0.05: out[-1]=(out[-1][0],max(out[-1][1],b),out[-1][2]+' | '+x)
        else: out.append((a,b,x))
    return out
def _filter(W,sp):
    # drop lone 'akbar' hits embedded in continuous recitation (no pause either side, no 'Allah akbar' pair)
    out=[]
    for a,b,txt in sp:
        words=txt.split()
        if 'sami' in txt: out.append((a,b,txt));continue
        if len(words)>=2 and not (len(words)==2 and words[0]!='الله' and words[0]!='اللهم' and words[1]!='اكبر'):
            out.append((a,b,txt));continue
        # find word indices inside span
        idx=[i for i,w in enumerate(W) if w[0]>=a+0.1-0.01 and w[1]<=b-0.1+0.01]
        if not idx: out.append((a,b,txt));continue
        i0,i1=idx[0],idx[-1]
        gb=(W[i0][0]-W[i0-1][1]) if i0>0 else 99
        ga=(W[i1+1][0]-W[i1][1]) if i1+1<len(W) else 99
        if gb>=0.5 or ga>=0.5: out.append((a,b,txt))
    return out
def _spans(W):
    t=[w[2] for w in W];n=len(t);out=[];k=0
    while k<n:
        if isakbar(t[k]) or (t[k] in('الله','اللهم') and k+1<n and isakbar(t[k+1])):
            s=k
            while s>0 and t[s-1] in('الله','اللهم') and W[k][0]-W[s-1][0]<4: s-=1
            e=k
            while e+1<n and (isakbar(t[e+1]) or t[e+1] in('الله','اللهم') and e+2<n and isakbar(t[e+2])): e+=1
            # sami'a / rabbana
            j=e+1
            if j<n and issm(t[j]) or (j+1<n and t[j]=='الله' and issm(t[j+1])):
                while j<n and (issm(t[j]) or t[j]=='الله' and j+1<n and issm(t[j+1])): j+=1
                e=j-1
                if j<n and t[j] in('ربنا','ولك','ولاك'):
                    while j<n and t[j] in('ربنا','ولك','ولاك','الحمد','الحاد','والحمد'): j+=1
                    e=j-1
            elif j<n and t[j] in('ربنا',) and j+1<n and t[j+1] in('ولك','ولاك'):
                while j<n and t[j] in('ربنا','ولك','ولاك','الحمد','الحاد','والحمد'): j+=1
                e=j-1
            out.append((max(0,W[s][0]-0.12),W[e][1]+0.12,' '.join(t[s:e+1])))
            k=e+1
        elif t[k]=='ربنا' and k+1<n and t[k+1] in('ولك','ولاك'):
            e=k
            while e+1<n and t[e+1] in('ولك','ولاك','الحمد','الحاد','والحمد'): e+=1
            out.append((max(0,W[k][0]-0.12),W[e][1]+0.12,' '.join(t[k:e+1])));k=e+1
        else: k+=1
    return out
def fcount(W):
    t=[w[2] for w in W];c=0;last=-99
    for k in range(len(t)):
        if t[k] in('بسم','الحمد','الحبد') and sum(1 for j in range(k,min(len(t),k+18)) if t[j] in FS)>=4 and W[k][0]-last>40:
            c+=1;last=W[k][0]
    return c
def cutspans(src,out,sp,dur):
    keep=[];p=0.0
    for s,e,_ in sorted(sp):
        if s>p+0.3: keep.append((p,s))
        p=max(p,e)
    if dur>p+0.3: keep.append((p,dur))
    fc=[];parts=[]
    for k,(s,e) in enumerate(keep):
        fc.append(f"[0:a]atrim={s:.2f}:{e:.2f},asetpts=PTS-STARTPTS,afade=t=in:d=0.04,afade=t=out:st={max(0,e-s-0.06):.2f}:d=0.06[a{k}]");parts.append(f"[a{k}]")
    fc.append(''.join(parts)+f"concat=n={len(keep)}:v=0:a=1[o]")
    subprocess.run(['ffmpeg','-v','error','-y','-i',src,'-filter_complex',';'.join(fc),'-map','[o]','-ac','1','-ar','32000','-c:a','libmp3lame','-b:a','48k',out],check=True)
def dur(p): return float(subprocess.run(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',p],capture_output=True,text=True).stdout)
def run(m,job,outdir,metadir):
    id_=job['id'];cur=f'/tmp/c_{id_}.mp3'
    urllib.request.urlretrieve(f'https://raw.githubusercontent.com/badr-turki-tilawat/turki-audio-trim/main/audio/{id_}.mp3',cur)
    log=[];W=None
    for it in range(4):
        wav=f'/tmp/c_{id_}.wav';subprocess.run(['ffmpeg','-v','error','-y','-i',cur,'-ac','1','-ar','16000',wav],check=True)
        W=trans(m,wav);os.remove(wav)
        sp=spans(W)
        if not sp: break
        log.append([[round(a,1),round(b,1),x] for a,b,x in sp])
        nxt=f'/tmp/c_{id_}_{it}.mp3';cutspans(cur,nxt,sp,dur(cur));os.replace(nxt,cur)
    t=[w[2] for w in W]
    meta={'id':id_,'iters':len(log),'removed':log,'v_fatiha':fcount(W),'v_head':' '.join(t[:6]),'v_tail':' '.join(t[-6:]),'dur':round(dur(cur),1),'left':len(spans(W))}
    meta['ok']=(meta['left']==0 and meta['v_fatiha']==2 and any(x in FS for x in t[:8]))
    os.makedirs(outdir,exist_ok=True);os.replace(cur,f'{outdir}/{id_}.mp3')
    json.dump(meta,open(f'{metadir}/{id_}.json','w'),ensure_ascii=False)
    return meta
if __name__=='__main__':
    jobs=json.load(open(sys.argv[1]));k=int(sys.argv[2]);n=int(sys.argv[3]);outdir=sys.argv[4];metadir=sys.argv[5]
    os.makedirs(metadir,exist_ok=True)
    m=WhisperModel('small',device='cpu',compute_type='int8',cpu_threads=int(os.environ.get('THREADS','2')))
    for i,j in enumerate(jobs):
        if i%n!=k: continue
        if os.path.exists(f'{metadir}/{j["id"]}.json'): continue
        t=time.time()
        try:
            r=run(m,j,outdir,metadir);print(j['id'],r['ok'],r['iters'],r['left'],r['v_fatiha'],r['dur'],round(time.time()-t),flush=True)
        except Exception as e: print('ERR',j['id'],repr(e)[:200],flush=True)
