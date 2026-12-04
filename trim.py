import json,os,re,subprocess,sys,time,urllib.request
from faster_whisper import WhisperModel
MODEL=os.environ.get('WMODEL','small')
def norm(w):
    w=re.sub(r'[\u064B-\u065F\u0670\u0640]','',w)
    w=re.sub('[إأآٱ]','ا',w);w=w.replace('ى','ي').replace('ة','ه')
    return re.sub(r'[^\u0621-\u064A]','',w)
def words(m,wav,t0=0.0):
    seg,_=m.transcribe(wav,language='ar',beam_size=1,condition_on_previous_text=False,word_timestamps=True)
    W=[]
    for s in seg:
        for x in (s.words or []):
            n=norm(x.word)
            if n: W.append((float(x.start)+t0,float(x.end)+t0,n))
    return W
def blocks(wav,noise='-35dB',d=0.7):
    r=subprocess.run(['ffmpeg','-v','info','-i',wav,'-af',f'silencedetect=noise={noise}:d={d}','-f','null','-'],capture_output=True,text=True).stderr
    v=[float(x) for x in re.findall(r'silence_(?:start|end): (-?[0-9.]+)',r)]
    dur=float(subprocess.run(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',wav],capture_output=True,text=True).stdout)
    sil=[(max(0,v[i]),v[i+1]) for i in range(0,len(v)-1,2)]
    B=[];prev=0.0
    for s,e in sil:
        if s-prev>0.25: B.append([prev,s])
        prev=e
    if dur-prev>0.25: B.append([prev,dur])
    return B,dur
def superblocks(B,gap=1.5):
    SB=[]
    for s,e in B:
        if SB and s-SB[-1][1]<gap: SB[-1][1]=e
        else: SB.append([s,e])
    return SB
FS=set('الرحمن الرحيم مالك يوم الدين اياك نعبد واياك نستعين اهدنا اهدن الصراط السراط المستقيم المغضوب العالمين رب الحمد بسم لله'.split())
def head_class(m,wav,s,e):
    """transcribe head of block; return (cls, tokens) cls in fatiha/adhan/other"""
    tmp='/tmp/_hc.wav'
    W=[];t=[]
    for tw in (24.0,12.0,30.0):
        subprocess.run(['ffmpeg','-v','error','-y','-ss',f'{s:.2f}','-t',f'{min(tw,e-s):.2f}','-i',wav,tmp],check=True)
        W=words(m,tmp,t0=s)
        t=[w[2] for w in W]
        if len(t)>=4: break
    fs=sum(1 for x in t[:18] if x in FS)
    fh=False
    for k in range(min(6,len(t))):
        if t[k] in ('بسم','الحمد','الحبد') and fs>=4: fh=True;break
    if 'الرحمن' in t[:7] and 'الرحيم' in t[:9]: fh=True
    adh=('اشهد' in t[:14]) or ('حي' in t[:14] and 'علي' in t[:14]) or sum(1 for x in t[:10] if x in('اكبر','اكبار'))>=3
    cls='fatiha' if fh else ('adhan' if adh else 'other')
    return cls,t
def is_marker(m,wav,s,e):
    tmp='/tmp/_mk.wav'
    subprocess.run(['ffmpeg','-v','error','-y','-ss',f'{max(0,s-0.3):.2f}','-t',f'{e-s+0.6:.2f}','-i',wav,tmp],check=True)
    W=words(m,tmp)
    t=[w[2] for w in W]
    if any('اكبر' in x for x in t) and len(t)<=9 and not any(x in FS for x in t): return True
    if 'سمع' in t and any(x.startswith('حمد') or x in ('حميده','حميدا') for x in t): return True
    if len(t)<=11 and (('ولك' in t and 'الحمد' in t) or ('ربنا' in t and 'الحمد' in t) or ('لمن' in t and any(x.startswith('حميد') for x in t))): return True
    if 'السلام' in t and 'عليكم' in t and len(t)<=9: return True
    return False
def head_refine(m,wav,s,e):
    tmp='/tmp/_hd.wav';a0=max(0,s-0.2);t1=min(e,s+9.0)
    subprocess.run(['ffmpeg','-v','error','-y','-ss',f'{a0:.2f}','-t',f'{t1-a0+0.4:.2f}','-i',wav,tmp],check=True)
    W=words(m,tmp,t0=a0)
    last=None
    for k,(a,b,w) in enumerate(W):
        if 'اكبر' in w and b-s<6.5: last=b
        elif last is not None and w not in ('الله','اللهم') and 'اكبر' not in w: break
    if last is not None and last+0.12<e-0.8:
        return last+0.12,True
    return s,False
def tail_refine(m,wav,s,e):
    tmp='/tmp/_tr.wav';t0=max(s,e-5.0)
    subprocess.run(['ffmpeg','-v','error','-y','-ss',f'{t0:.2f}','-t',f'{e-t0+0.4:.2f}','-i',wav,tmp],check=True)
    W=words(m,tmp,t0=t0)
    for k,(a,b,w) in enumerate(W):
        if 'اكبر' in w:
            j=k-1
            while j>=0 and W[j][2] in('الله','اللهم'): j-=1
            if j<k-1 and j>=0 and W[j+1][0]>t0+0.2:
                return max(s+0.5,W[j+1][0]-0.12),True
            if 'الله' in w and w!='الله':
                return max(s+0.5,a-0.12),True
    return e,False
def plan(m,wav,mode):
    B,dur=blocks(wav)
    B=superblocks(B)
    log=[]
    hcache={};mcache={}
    def hc(k):
        if k not in hcache:
            s,e=B[k]
            hcache[k]=head_class(m,wav,s,e)[0] if e-s>=3.2 else "short"
        return hcache[k]
    def mk(k):
        if k not in mcache:
            s,e=B[k]
            mcache[k]=(e-s)<=9.0 and is_marker(m,wav,s,e)
        return mcache[k]
    i1=None
    for k in range(len(B)):
        if hc(k)=='fatiha': i1=k;break
    if i1 is None:
        return None,'nofatiha',dur,log
    keep=[]
    def emit(i,k):
        if k<=i: return
        s=B[i][0];e=B[k-1][1]
        if B[i][1]-B[i][0]>4:
            s2,chh=head_refine(m,wav,B[i][0],B[i][1])
            if chh: log.append(('merged_head',round(s,1),round(s2,1)));s=s2
        e2,ch=tail_refine(m,wav,B[k-1][0],e)
        if ch: log.append(('merged_tail',round(e,1),round(e2,1)));e=e2
        if e>s+1: keep.append([round(s,2),round(e,2),k-i])
    k=i1
    while k<len(B) and not (k>i1 and mk(k)): k+=1
    emit(i1,k);log.append(('r1_end_marker_block',round(B[k][0],1) if k<len(B) else None))
    r1k=k
    i2=None
    for kk in range(r1k,len(B)):
        if hc(kk)=='fatiha': i2=kk;break
    st='ok'
    if i2 is None:
        st='one_rakah'
        return keep,st,dur,log
    k=i2
    while k<len(B) and not (k>i2 and mk(k)): k+=1
    emit(i2,k)
    keep.sort()
    return keep,st,dur,log
def cut(src,keep,out,pre=0.3,post=0.25):
    parts=[];fc=[]
    for k,(s,e,_) in enumerate(keep):
        s=max(0,s-pre);e=e+post
        fc.append(f"[0:a]atrim={s:.2f}:{e:.2f},asetpts=PTS-STARTPTS,afade=t=in:d=0.05,afade=t=out:st={max(0,e-s-0.08):.2f}:d=0.08[a{k}]")
        parts.append(f"[a{k}]")
    fc.append(''.join(parts)+f"concat=n={len(keep)}:v=0:a=1[o]")
    subprocess.run(['ffmpeg','-v','error','-y','-i',src,'-filter_complex',';'.join(fc),'-map','[o]','-ac','1','-ar','32000','-c:a','libmp3lame','-b:a','48k',out],check=True)
def fatiha_heads(W):
    t=[w[2] for w in W];out=[];n=len(t)
    for k in range(n):
        if t[k] in ('بسم','الحمد','الحبد'):
            c=sum(1 for j in range(k,min(n,k+18)) if t[j] in FS)
            if c>=4:
                a=W[k][0]
                if not out or a-out[-1]>40: out.append(a)
        if t[k]=='الرحمن' and k>=1 and 'الرحيم' in t[k+1:k+4]:
            a=W[k][0]-min(6.0,W[k][0])
            a=max(0.0,a)
            if not out or a-out[-1]>40: out.append(a)
    return out
def verify(m,out):
    vw='/tmp/_v.wav';subprocess.run(['ffmpeg','-v','error','-y','-i',out,'-ac','1','-ar','16000',vw],check=True)
    seg,_=m.transcribe(vw,language='ar',beam_size=1,condition_on_previous_text=False,word_timestamps=True)
    VW=[]
    for s in seg:
        for x in (s.words or []):
            n=norm(x.word)
            if n: VW.append((float(x.start),float(x.end),n))
    t=[w[2] for w in VW]
    mk=0
    for k,x in enumerate(t):
        if 'اكبر' in x and (k>=1 and t[k-1] in('الله','اللهم') or 'الله' in x): mk+=1
        if x=='سمع' and k+1<len(t) and t[k+1].startswith('حمد'): mk+=1
    B,dur=blocks(vw,d=0.6)
    iso=0
    for k,(s,e) in enumerate(B):
        gl=s-(B[k-1][1] if k else 0)>=1.3 or k==0
        gr=(B[k+1][0] if k+1<len(B) else dur+9)-e>=1.3
        if gl and gr and e-s<=3.6: iso+=1
    ctx=[]
    for k,x in enumerate(t):
        if ('اكبر' in x and (k>=1 and t[k-1] in('الله','اللهم') or 'الله' in x)) or (x=='سمع' and k+1<len(t) and t[k+1].startswith('حمد')):
            ctx.append([round(VW[k][0],1),' '.join(t[max(0,k-4):k+5])])
    return {'v_ctx':ctx,'v_marker_words':mk,'v_fatiha':len(fatiha_heads(VW)),'v_isolated_short':iso,'v_head':' '.join(t[:6]),'v_tail':' '.join(t[-6:]),'dur':round(dur,1)}
def run(job,m,outdir,metadir):
    id_=job['id'];url=job['url'];mode=job.get('mode','fard')
    src=f'/tmp/w_{id_}.mp3';wav=f'/tmp/w_{id_}.wav'
    if not os.path.exists(src): urllib.request.urlretrieve(url,src)
    subprocess.run(['ffmpeg','-v','error','-y','-i',src,'-ac','1','-ar','16000',wav],check=True)
    meta={'id':id_,'url':url}
    if mode=='scan':
        B,dur=blocks(wav)
        B=superblocks(B)
        nmk=0;nadh=0
        for k,(s,e) in enumerate(B):
            if e-s<=9.0:
                if is_marker(m,wav,s,e): nmk+=1
            elif e-s>=3.2:
                if head_class(m,wav,s,e)[0]=='adhan': nadh+=1
        meta.update(status='scan',dur=round(dur,1),markers=nmk,adhan=nadh)
        if nmk==0 and nadh==0:
            meta['status']='clean';meta['ok']=True
            json.dump(meta,open(f'{metadir}/{id_}.json','w'),ensure_ascii=False)
            os.path.exists(wav) and os.remove(wav);os.remove(src)
            return meta
        mode='fard'
    keep,st,sdur,log=plan(m,wav,mode)
    meta['status']=st;meta['src_dur']=round(sdur,1);meta['log']=log
    if keep:
        out=f'{outdir}/{id_}.mp3';cut(src,keep,out)
        meta['keep']=keep
        meta.update(verify(m,out))
        vt=meta['v_head'].split()
        meta['v_head_fatiha']=any(x in FS for x in vt[:8])
        meta['ok']=(st=='ok' and meta['v_marker_words']==0 and meta['v_fatiha']==2 and meta['v_isolated_short']==0 and meta['v_head_fatiha'])
    json.dump(meta,open(f'{metadir}/{id_}.json','w'),ensure_ascii=False)
    os.path.exists(wav) and os.remove(wav);os.remove(src)
    return meta
if __name__=='__main__':
    jobs=json.load(open(sys.argv[1]));k=int(sys.argv[2]);n=int(sys.argv[3]);outdir=sys.argv[4];metadir=sys.argv[5]
    os.makedirs(outdir,exist_ok=True);os.makedirs(metadir,exist_ok=True)
    m=WhisperModel(MODEL,device='cpu',compute_type='int8',cpu_threads=int(os.environ.get('THREADS','4')))
    for i,j in enumerate(jobs):
        if i%n!=k: continue
        if os.path.exists(f'{metadir}/{j["id"]}.json'): continue
        t=time.time()
        try:
            r=run(j,m,outdir,metadir);print(j['id'],r['status'],r.get('ok'),r.get('dur'),round(time.time()-t),flush=True)
        except Exception as e: print('ERR',j['id'],repr(e)[:200],flush=True)
