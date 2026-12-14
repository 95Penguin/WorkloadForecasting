"""Archive only selected analysis outputs. Exclude caches, raw inputs and model code."""
from zipfile import ZipFile, ZIP_DEFLATED
from utils.protocol import ROOT

def package():
    base=ROOT/'results'
    paths=[]
    for folder,ext in [('v10','md csv png pdf'),('v11/full','csv'),('v12','md csv'),
                       ('v13/verified','csv'),('v14','md csv pdf png')]:
        for kind in ext.split():
            group=sorted((base/folder).glob('*.'+kind))
            assert group, (folder,kind)
            paths.extend(group)
    paths.extend(base/f for f in ('v13/manifest.json','v13/protocol.md','v13/report.md',
        'v13/efficiency.csv','review/select_one.csv','cold_audit/folds.csv','v4/metrics.csv'))
    assert len(list((base/'v14').glob('*.pdf')))==7
    target=base/'paper_results.zip'
    with ZipFile(target.with_suffix('.tmp'), 'w', compression=ZIP_DEFLATED) as z:
        for f in paths:
            z.write(f,f.relative_to(base))
        for version in [10,12,13]:
            f=ROOT/'docs/experiments'/f'EXPERIMENTS_V{version}.md'
            z.write(f,f.name)
    with ZipFile(target.with_suffix('.tmp')) as z:
        assert z.testzip() is None and len(z.namelist())==len(paths)+3
        print(len(z.namelist()),'files checked')
    target.with_suffix('.tmp').replace(target)
    print(target,target.stat().st_size)

if __name__=='__main__':
    package()
