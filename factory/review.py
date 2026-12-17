"""Defensive regression checks. Inputs are source and synthetic policy fixtures only."""
from pathlib import Path
import re
def assess(files):
    failures=[]
    def need(ok,label):
        if not ok: failures.append(label)
    main=files.get('src/main.rs','')
    guard=files.get('src/guard.rs','')
    agent=files.get('src/agent.rs','')
    auth=files.get('src/auth.rs','')
    web=files.get('web/index.html','')
    need('bind_addr.ip().is_loopback()' in main and '0.0.0.0:' not in main,'network scope')
    need('CorsLayer::permissive' not in main and 'guard::guard(' in main and 'if !trusted(' in guard,'browser boundary')
    need('if !Self::desktop_allowed(name)' in agent and 'tools.retain(' in agent,'tool dispatch')
    need('!self.verify_invite_code(passcode)' in auth and 'rand::random' in auth,'session control')
    need('clearTimeout(idleDeadline)' in web and '60000' in web,'session timeout')
    need('local_reply_wav(&reply)' in files.get('src/voice.rs','') and '!local_only &&' in files.get('src/voice.rs',''),'paid fallback')
    need(not any(re.search(r'(?i)(?:sk-[A-Za-z0-9_-]{40,}|BEGIN (?:RSA |OPENSSH )?PRIVATE KEY)',x) for x in files.values()),'credential handling')
    return failures
def exercise(root):
    source={str(f.relative_to(root)):f.read_text() for d in ('src','web') for f in (root/d).rglob('*') if f.suffix in ('.rs','.html','.js')}
    findings=assess(source)
    if findings: raise ValueError('Review findings: '+str(findings))
    cases=[('src/main.rs','bind_addr.ip().is_loopback()','network scope'),
        ('src/guard.rs','if !trusted(','browser boundary'),
        ('src/agent.rs','if !Self::desktop_allowed(name)','tool dispatch'),
        ('src/auth.rs','!self.verify_invite_code(passcode)','session control'),
        ('web/index.html','clearTimeout(idleDeadline)','session timeout'),
        ('src/voice.rs','!local_only &&','paid fallback')]
    for file,marker,expected in cases:
        fixture={**source,file:source[file].replace(marker,'[omitted]')}
        if expected not in assess(fixture): raise ValueError('Missed regression '+expected)
    if 'credential handling' not in assess({**source,'fixture':'sk-'+'X'*48}):raise ValueError('Missed synthetic secret')
    return [x[2] for x in cases]+['credential handling']
