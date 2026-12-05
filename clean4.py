import json,os,sys,time,subprocess,urllib.request
import clean as C
from faster_whisper import WhisperModel
FW=('الحمد','الحبد','الحد','الحب','الحمل','الحمت','الحند','الحمن','بسم','رب','العالمين')
FS3=set(C.FS)|{'العالمين','رب','لله','الحمد'}
def fat_at(W,t0,win=45):
    ws=[w[2] for w in W if t0-1<=w[0]<=t0+win]
    return sum(1 for x in ws if x in FS3)>=5
def first_fatiha(W):
    for k,(s,e,w) in enumerate(W):
        if w in FW:
            ws=[x[2] for x in W[k:k+22]]
            if sum(1 for x in ws if x in FS3)>=6: return s
    return None
def groups(sp,gap=40):
    G=[]
    for a,b,x in sorted(sp):
        if G and a-G[-1][1]<gap: G[-1][1]=max(G[-1][1],b)
        else: G.append([a,b])
    return G
SMX=('سمع','سنع','سبع','سميع','سبيع','سمعا')
def smi(W,after):
    t=[w[2] for w in W]
    for k,w in enumerate(W):
        if w[0]<=after: continue
        if t[k] in SMX and k+1<len(t) and (t[k+1] in('الله','لمن') or t[k+1].startswith('لمن')): return w[0]
        if t[k]=='لمن' and k>0 and t[k-1]=='الله' and t[k+1:k+2] and t[k+1].startswith('حم'): return W[k-1][0]
    return None
def endbefore(W,t,lo):
    prev=[w for w in W if w[1]<=t+0.05 and w[0]>=lo]
    if not prev: return t-0.12
    last=prev[-1]
    return last[1]+0.45 if t-last[1]>=3.0 else t-0.12
def plan(W,dur):
    f1=first_fatiha(W)
    allsp=C.spans(W)
    G0=groups([s for s in allsp if s[0]<120])
    gend=G0[0][1] if G0 and G0[0][0]<100 else 0
    if f1 is None or f1>gend+45:
        f1=gend+2.0;st=gend+0.8
    else:
        st=max(0,f1-1.5)
    f1=min(f1,st+30)
    sp=[s for s in allsp if s[0]>st+0.3]
    G=groups(sp)
    T=[g for g in G if g[0]>f1+30]
    if len(T)<1: return None,'lt1'
    t1=T[0]
    if not fat_at(W,t1[1]-1,55): return None,'nofat2'
    r2s=t1[1]
    cand=[g[0] for g in T[1:] if g[0]-r2s>40]
    if not cand: return None,'noend'
    t2=min(cand)
    e1=endbefore(W,t1[0],f1)
    e2=endbefore(W,t2,r2s)
    inner=[s for s in sp if (st<=s[0]<t1[0]) or (r2s<=s[0]<t2)]
    return (st,e1,r2s,e2,inner),'ok'
def run(m,job,outdir,metadir):
    id_=job['id'];src=f'/tmp/s_{id_}.mp3'
    urllib.request.urlretrieve(job['url'],src)
    wav=f'/tmp/s_{id_}.wav';subprocess.run(['ffmpeg','-v','error','-y','-i',src,'-ac','1','-ar','16000',wav],check=True)
    W=C.trans(m,wav);os.remove(wav);d=C.dur(src)
    pl,why=plan(W,d);meta={'id':id_,'plan':why,'src_dur':round(d,1)}
    if pl is None:
        json.dump(meta,open(f'{metadir}/{id_}.json','w'),ensure_ascii=False);os.remove(src);meta['ok']=False;return meta
    st,e1,s2,e2,inner=pl
    meta['plan_t']=[round(x,1) for x in (st,e1,s2,e2)]
    # cut: keep [st,e1-0.1] + [s2,e2-0.12], remove inner spans
    keep=[(st,e1),(s2,e2)]
    out=f'/tmp/o_{id_}.mp3'
    fc=[];parts=[];k=0
    segs=[]
    for a,b in keep:
        p=a
        for s,e,_ in sorted(inner):
            if a<=s<b:
                if s>p+0.3: segs.append((p,s))
                p=max(p,e)
        if b>p+0.3: segs.append((p,b))
    for k,(a,b) in enumerate(segs):
        fc.append(f"[0:a]atrim={a:.2f}:{b:.2f},asetpts=PTS-STARTPTS,afade=t=in:d=0.04,afade=t=out:st={max(0,b-a-0.06):.2f}:d=0.06[a{k}]");parts.append(f"[a{k}]")
    fc.append(''.join(parts)+f"concat=n={len(segs)}:v=0:a=1[o]")
    subprocess.run(['ffmpeg','-v','error','-y','-i',src,'-filter_complex',';'.join(fc),'-map','[o]','-ac','1','-ar','32000','-c:a','libmp3lame','-b:a','48k',out],check=True)
    os.remove(src)
    # verify by re-transcribing
    wav=f'/tmp/o_{id_}.wav';subprocess.run(['ffmpeg','-v','error','-y','-i',out,'-ac','1','-ar','16000',wav],check=True)
    V=C.trans(m,wav);os.remove(wav);od=C.dur(out)
    t=[w[2] for w in V]
    meta.update(dur=round(od,1),left=len(C.spans(V)),v_head=' '.join(t[:6]),v_tail=' '.join(t[-6:]),n_inner=len(inner))
    # tail check: any marker words in the last 12s
    tailm=[w for w in V if w[0]>od-12 and (C.isakbar(w[2]) or w[2] in('سمع','لمن','ربنا','سبيع'))]
    meta['tailcue']=len(tailm)>0
    meta['ok']=(meta['left']==0 and not meta['tailcue'] and any(x in C.FS for x in t[:8]))
    os.makedirs(outdir,exist_ok=True);os.replace(out,f'{outdir}/{id_}.mp3')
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
            r=run(m,j,outdir,metadir);print(j['id'],r.get('ok'),r.get('plan'),r.get('plan_t'),r.get('dur'),round(time.time()-t),flush=True)
        except Exception as e: print('ERR',j['id'],repr(e)[:200],flush=True)
