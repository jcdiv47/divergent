"""idle.py <divergent-server> <new folder> [<grown tenant folder>]: memory and idle work of 1 and of 8 spaces, each a
process of its own, over 20 s. The grown folder is the `tenant` of a plain probe run with many turns."""
import json,os,re,shutil,subprocess,sys,time
server,root,grown=sys.argv[1],sys.argv[2],(sys.argv+[None])[3]
linux=sys.platform=="linux"; tick=os.sysconf("SC_CLK_TCK")
def stat(p):
    if linux:
        f=open(f"/proc/{p}/stat").read().rsplit(")",1)[1].split(); cpu=(int(f[11])+int(f[12]))/tick
        s=dict(re.findall(r"(\w+):\s+(\d+)",open(f"/proc/{p}/smaps_rollup").read())); st=open(f"/proc/{p}/status").read()
        sw=sum(int(re.search(r"^voluntary_ctxt_switches:\s+(\d+)",open(f"/proc/{p}/task/{t}/status").read(),re.M)[1]) for t in os.listdir(f"/proc/{p}/task"))
        return {"rss":int(s["Rss"])/1024,"own":(int(s["Private_Dirty"])+int(s["Private_Clean"]))/1024,"cpu":cpu,"wakes":sw,"threads":len(os.listdir(f"/proc/{p}/task"))}
    r=subprocess.run(["ps","-o","rss=,time=","-p",str(p)],capture_output=True,text=True).stdout.split(); m,s=r[1].split(":")
    f=subprocess.run(["footprint","-p",str(p)],capture_output=True,text=True).stdout; k=re.search(r"Footprint: ([\d.]+) (\w+)",f)
    return {"rss":int(r[0])/1024,"own":float(k[1])*{"KB":1/1024,"MB":1}[k[2]] if k else 0,"cpu":int(m)*60+float(s),"wakes":0,"threads":0}
def run(label,folders,window):
    ps=[]
    for f in folders:
        p=subprocess.Popen([server,"--data",f],stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL); p.stdin.write(b'{"type":"hello"}\n'); p.stdin.close(); ps.append(p)
    time.sleep(8); a=[stat(p.pid) for p in ps]; time.sleep(window); b=[stat(p.pid) for p in ps]
    n=len(ps); mean=lambda k:sum(x[k] for x in b)/n
    print(f"{label:28} own {mean('own'):6.1f} MB each, rss {mean('rss'):6.1f} MB, threads {b[0]['threads']}, start cpu {sum(x['cpu'] for x in a)/n:.2f} s, idle cpu {sum(y['cpu']-x['cpu'] for x,y in zip(a,b))/n/window*100:.4f} %, wakes/s {sum(y['wakes']-x['wakes'] for x,y in zip(a,b))/n/window:.2f}",flush=True)
    for p in ps: p.kill(); p.wait()
os.makedirs(root,exist_ok=True); one=f"{root}/s0"
if grown:
    g=f"{root}/grown"; os.makedirs(g,exist_ok=True); shutil.copytree(grown,f"{g}/space",dirs_exist_ok=True); open(f"{g}/divergent-server.json","w").write('{"layout":1}\n')
w=20
run("1 new space",[one],w); run("8 new spaces",[f"{root}/s{i}" for i in range(8)],w)
if grown: run("1 space, 5,000 turns",[g],w)
