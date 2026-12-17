#!/usr/bin/env python3
"""Local, review-only queue. Never updates a source checkout."""
from pathlib import Path
from review import exercise
from intel import audit
import urllib.error
import argparse, datetime, hashlib, json, os, re, shutil, socket, statistics, subprocess, sys, tempfile, time, urllib.request, uuid, zipfile
HERE=Path(__file__).resolve().parent
WORK=HERE/'.work'
QUEUE=HERE/'jobs'
QUEUE.mkdir(exist_ok=True)
WORK.mkdir(exist_ok=True)
def save(p,obj):
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(obj,indent=2)+'\n')
    t.replace(p)
def check(ok,message):
    if not ok: raise ValueError(message)
def sha(data): return hashlib.sha256(data).hexdigest()
def benchmark(rows):
    check(len(rows)>=20,'Need 20 paired trials')
    check(len({x['id'] for x in rows})==len(rows),'Duplicate trial')
    for x in rows:
        for k in ['a_usd','b_usd','a_ms','b_ms']:
            check(type(x[k]) in [int,float] and 0<x[k]<1e7,'Invalid measurement')
        check(type(x['passed'])==bool and x['quality'] in [1,2,3,4,5],'Missing review')
    savings=1-sum(x['b_usd'] for x in rows)/sum(x['a_usd'] for x in rows)
    success=sum(x['passed'] for x in rows)/len(rows)
    quality=statistics.mean(x['quality'] for x in rows)
    latency=statistics.median(x['b_ms']/x['a_ms'] for x in rows)
    return dict(pairs=len(rows),savings=savings,completion=success,quality=quality,median_time_ratio=latency,
        passed=savings>=.8 and success>=.95 and quality>=4 and latency<=2)
def smoke(binary):
    with tempfile.TemporaryDirectory() as t:
        for restart in [False,True]:
            with socket.socket() as s:
                s.bind(('127.0.0.1',0))
                host='127.0.0.1:'+str(s.getsockname()[1])
            env=dict(HOME=t,PATH=os.environ['PATH'],FIELDLOG_BIND=host,FIELDLOG_DATA_DIR=t+'/data',FIELDLOG_RT_DAILY_CENTS='1')
            p=subprocess.Popen([binary],cwd=t,env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            def post(path,body):
                req=urllib.request.Request('http://'+host+'/api/voice/'+path,json.dumps(body).encode(),{'Content-Type':'application/json'})
                with urllib.request.urlopen(req,timeout=3) as r: return json.load(r)
            try:
                for _ in range(100):
                    try:
                        with socket.create_connection(('127.0.0.1',int(host.split(':')[1])),.2): break
                    except OSError: time.sleep(.05)
                check(p.poll() is None,'Smoke server exited')
                # Synthetic unrelated origin, no credentials and no tool invocation.
                req=urllib.request.Request('http://'+host+'/api/node/info',headers={'Origin':'https://foreign.invalid'})
                try:
                    with urllib.request.urlopen(req,timeout=3): raise ValueError('Untrusted origin allowed')
                except urllib.error.HTTPError as e:
                    check(e.code==403,'Unexpected origin response')
                if not restart:
                    for i in [1,1,2]:
                        r=post('receipt',dict(id=str(i),ai=200,ti=0,to=0,ao=0))
                        check(r==dict(micros=6400*i,economy=i==2),'Wrong threshold or duplicate')
                check(post('realtime-session',{})=={'economy':True},'Economy route did not persist')
            finally:
                p.terminate()
                try:p.wait(3)
                except subprocess.TimeoutExpired:p.kill();p.wait()
def run(job,measurements):
    info=json.loads(job.read_text())
    src=(HERE/Path(info['source']).expanduser()).resolve()
    rid=job.stem+'-'+uuid.uuid4().hex[:8]
    root=WORK/rid
    root.mkdir()
    out=HERE/'runs'/rid
    out.mkdir(parents=True)
    report=dict(job=job.stem,state='RUNNING',started=datetime.datetime.now(datetime.timezone.utc).isoformat(),gates=[],production='BLOCKED')
    def stage(label):
        print(label,flush=True)
        report['gates'].append(label)
        save(out/'report.json',report)
    env={k:v for k,v in os.environ.items() if k in ['PATH','HOME','LANG','CARGO_HOME','RUSTUP_HOME','TMPDIR']}
    target=WORK/'target'
    env['CARGO_TARGET_DIR']=str(target)
    env['GIT_CEILING_DIRECTORIES']=str(WORK)
    if sys.platform=='darwin' and Path('/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk').exists():
        env.update(DEVELOPER_DIR='/Library/Developer/CommandLineTools',SDKROOT='/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk')
    def cmd(*args,stdin=None):
        r=subprocess.run(args,input=stdin,cwd=root,env=env,capture_output=True,timeout=600)
        if r.returncode: raise RuntimeError(args[0]+' failed: '+r.stderr.decode(errors='replace')[-1000:])
        return r.stdout
    def files():
        result={}
        for f in root.rglob('*'):
            check(not f.is_symlink(),'Symlink excluded')
            if f.is_file():
                k=str(f.relative_to(root))
                check(k in ('Cargo.lock','Cargo.toml') or re.fullmatch(r'(src|web)/[\w./-]+\.(rs|html|js|css)',k),'Unexpected file '+k)
                data=f.read_bytes()
                check(not re.search(rb'sk-[\w-]{40,}|BEGIN (?:RSA |OPENSSH )?PRIVATE KEY',data),'Possible credential in '+k)
                result[k]=sha(data)
        return result
    try:
        for name in ['src','web','Cargo.lock','Cargo.toml']:
            f=src/name
            check(not f.is_symlink(),'Source symlink')
            if f.is_dir():shutil.copytree(f,root/name,symlinks=True)
            else:shutil.copy2(f,root/name)
        original=files()
        report['baseline']=sha(json.dumps(original,sort_keys=True).encode())
        stage('Snapshot isolated')
        if info.get('patch'):
            patch=(HERE/info['patch']).read_bytes()
            cmd('git','apply','-p1','--check','-',stdin=patch)
            cmd('git','apply','-p1','-',stdin=patch)
        else:
            check(info.get('agent') and args.agent,'No patch. Use --agent for an explicit Codex job.')
            cmd('codex','exec','--skip-git-repo-check','--sandbox','workspace-write','--ephemeral',
                'Implement this ticket in this isolated Rust snapshot only. Do not deploy, access credentials or use external services. '+info['agent'])
        updated=files()
        changed=sorted(k for k in set(original)|set(updated) if original.get(k)!=updated.get(k))
        check(changed and set(changed)<=set(info['allow']),'Scope mismatch '+str(changed))
        report['changed']=changed
        stage('Scope and credential patterns checked')
        # Unreviewed agent output is data. Do not run its build scripts or tests.
        if not info.get('patch') or info.get('reviewed_patch')!=sha(patch) or info.get('reviewed_base')!=report['baseline']:
            report['state']='NEEDS SOURCE REVIEW'
            report['candidate_path']=str(root)
            stage('Source held before execution')
            return
        if info.get('adaptive'):
            report['synthetic_checks']=exercise(root)
            stage('Defensive mutation tests passed')
        try:
            report['dependencies']=audit(root/'Cargo.lock')
        except Exception:
            report['dependencies']={'error':'Advisory data unavailable'}
        stage('Dependency review recorded')
        for f in (root/'web').glob('*.html'):
            for script in re.findall(r'<script>(.*?)</script>',f.read_text(),re.S):
                cmd('node','--check','-',stdin=script.encode())
        stage('Inline JavaScript parsed')
        tests=cmd('cargo','test','--locked','--offline').decode()
        check('test result: ok.' in tests and re.search(r'test result: ok[.] [1-9][0-9]* passed;',tests),'Rust tests missing')
        for expected in info.get('tests',[]):check(expected+' ... ok' in tests,'Missing test '+expected)
        report['tests']=re.findall(r'test result: .*',tests)
        stage('Rust tests passed')
        cmd('cargo','build','--locked','--offline')
        stage('Debug build passed')
        if info.get('adaptive'):
            smoke(target/'debug/fieldlog-node')
            stage('HTTP origin denial, tier boundary, duplicate and restart checks passed')
        check(updated==files(),'Source changed during tests')
        if measurements:
            report['benchmark']=benchmark(json.loads(Path(measurements).read_text()))
            report['production']='MANUAL REVIEW' if report['benchmark']['passed'] else 'BLOCKED'
            report['evidence_sha256']=sha(Path(measurements).read_bytes())
        else:report['benchmark']='No paired measurements supplied'
        deps=report['dependencies']
        if deps.get('error') or deps.get('advisories') or not deps.get('public_crates') or deps.get('kev_version') in [None,'unavailable']:
            report['production']='BLOCKED'
        report['independent_review']='Required before release'
        report['patch_sha256']=sha(patch)
        report['artifact']='Source review only. No automatic deployment.'
        archive=out/'candidate.zip'
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
            for k in sorted(updated):z.write(root/k,k)
        report['sha256']=sha(archive.read_bytes())
        report['state']='REVIEW'
        stage('Review archive built')
    except Exception as e:
        report['state']='FAILED'
        report['production']='BLOCKED'
        report['failure']=str(e)[:1200]
        raise
    finally:
        save(out/'report.json',report)
        print(out/'report.json')
if __name__=='__main__':
    import fcntl
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['run','queue','status'])
    parser.add_argument('ticket',nargs='?',default='adaptive')
    parser.add_argument('--agent',action='store_true')
    parser.add_argument('--measurements')
    args=parser.parse_args()
    check(re.fullmatch(r'[a-zA-Z0-9_-]+',args.ticket),'Invalid ticket')
    lock=open(WORK/'factory.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if args.action=='status':
        for f in sorted(HERE.glob('runs/*/report.json'),key=lambda f:f.stat().st_mtime):
            r=json.loads(f.read_text());print(f.parent.name,r['state'],r['production'])
    elif args.action=='queue':
        check(not args.measurements,'Use per-job evidence')
        for f in sorted(QUEUE.glob('*.json')):
            if json.loads(f.read_text()).get('enabled'):run(f,None)
    else:run(QUEUE/(args.ticket+'.json'),args.measurements)
