import subprocess,numpy as np,sys
def env(path,hop=0.05):
    raw=subprocess.run(['ffmpeg','-v','error','-i',path,'-ac','1','-ar','16000','-f','s16le','-'],capture_output=True).stdout
    x=np.frombuffer(raw,dtype=np.int16).astype(np.float32)/32768
    n=int(16000*hop);k=len(x)//n
    r=np.sqrt((x[:k*n].reshape(k,n)**2).mean(1)+1e-10)
    return 20*np.log10(r)
def clusters(db,hop=0.05,mingap=1.2,margin=10):
    fl=np.percentile(db,10);th=fl+margin
    sp=db>th
    # smooth: close tiny gaps (<mingap)
    segs=[];s=None
    for i,v in enumerate(sp):
        if v and s is None:s=i
        if not v and s is not None:
            segs.append([s,i]);s=None
    if s is not None:segs.append([s,len(sp)])
    # merge by gap
    out=[]
    for a,b in segs:
        if out and (a-out[-1][1])*hop<mingap: out[-1][1]=b
        else: out.append([a,b])
    return [(a*hop,b*hop) for a,b in out],fl,th
if __name__=='__main__':
    db=env(sys.argv[1]);cl,fl,th=clusters(db,mingap=float(sys.argv[2]) if len(sys.argv)>2 else 1.2)
    print('floor',round(fl,1),'th',round(th,1),'n',len(cl))
    prev=0
    for a,b in cl: print(round(a,1),round(b,1),'dur',round(b-a,1),'gap',round(a-prev,1));prev=b
