"""Only public registry coordinates leave the machine. No source files uploaded."""
import datetime, json, hashlib, tomllib, subprocess
from pathlib import Path
def fetch(url, body=None):
    cmd=['curl','--fail','--silent','--show-error','--max-time','25','--retry','1']
    if body is not None:cmd+=['-H','Content-Type: application/json','--data-binary','@-']
    return json.loads(subprocess.check_output(cmd+[url],input=json.dumps(body).encode() if body else None))
def audit(path):
    lock=path.read_bytes()
    crates=[p for p in tomllib.loads(lock.decode())['package'] if p.get('source','').startswith('registry+https://github.com/rust-lang/crates.io-index')]
    queries=[{'package':{'name':p['name'],'ecosystem':'crates.io'},'version':p['version']} for p in crates]
    found=[]
    for offset in range(0,len(queries),100):
        batch=queries[offset:offset+100]
        results=fetch('https://api.osv.dev/v1/querybatch',{'queries':batch})['results']
        if len(results)!=len(batch):raise ValueError('Incomplete OSV results')
        for q,row in zip(batch,results):
            if row.get('next_page_token'):raise ValueError('Partial result')
            for v in row.get('vulns',[]):
                found.append([q['package']['name'],q['version'],v['id']])
    result={'checked':datetime.datetime.now(datetime.timezone.utc).isoformat(),'sha256':hashlib.sha256(lock).hexdigest(),'public_crates':len(queries),'advisories':found}
    try:
        kev=fetch('https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json')
        known={v['cveID'] for v in kev['vulnerabilities']}
        result.update(kev_version=kev['catalogVersion'],kev_matches=[])
        for vid in sorted({r[2] for r in found}):
            aliases=fetch('https://api.osv.dev/v1/vulns/'+vid).get('aliases',[])
            result['kev_matches']+=sorted(known.intersection([vid]+aliases))
    except Exception:result['kev_version']='unavailable'
    return result
if __name__=='__main__':
    report=audit(Path.home()/'dev/fieldlog-node/Cargo.lock')
    Path(__file__).with_name('intel.json').write_text(json.dumps(report,indent=2))
    print(report)
