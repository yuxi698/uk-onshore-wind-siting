"""Offline reproduction. Run python run.py for the processed-input analysis or
python run.py --raw for full regeneration with your local course and WDPA files."""
import argparse,subprocess,sys,pathlib,time,os
root=pathlib.Path(__file__).resolve().parent
arg=argparse.ArgumentParser()
arg.add_argument('--raw',action='store_true',help='Rebuild every layer from the locally held source data')
arg.add_argument('--check',action='store_true',help='Only run checks on results already present')
opts=arg.parse_args()
import hashlib,zipfile
if not opts.raw and not (root/'outputs'/'layers.npz').exists():
    packed=root/'inputs.zip'
    if hashlib.sha256(packed.read_bytes()).hexdigest()!='2e80da9c39220dea3250c1cbd3be01970e0d1ac506ded55c8c71aa23d509cd73':
        sys.exit("The input archive has changed. Restore the original inputs.zip or supply your own processed data.")
    with zipfile.ZipFile(packed) as z:
        for entry in z.namelist():
            if not (root/entry).exists(): z.extract(entry,root)
if opts.raw:
    for name in ['datasets/downloaded/wdpa_gbr.gpkg','datasets/wind_speed_5km.nc']:
        if not (root/name).is_file():sys.exit('Missing source: '+name+'. See README.md for instructions, or run without --raw.')
elif not (root/'outputs'/'layers.npz').is_file(): sys.exit('No processed input, use --raw or restore outputs/layers.npz.')
env=dict(os.environ,PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',MPLBACKEND='Agg',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
order=['06'] if opts.check else (['01','02'] if opts.raw else [])+['02b','03','04','04b','05','06','07']
if not opts.raw and not opts.check: order.insert(0,"01")
for prefix in order:
    file=next((root).glob(prefix+'_*.py'))
    t=time.time()
    print('Running',file.name,flush=True)
    r=subprocess.run([sys.executable,'-u',file.name],env=env,cwd=root,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    txt=r.stdout.decode('utf-8',errors='replace')
    for key,value in [(str(root),'.'),(str(pathlib.Path.home()),'<user>'),(str(pathlib.Path(sys.prefix)),'<environment>')]:
        txt=txt.replace(key,value)
    (root/'outputs'/('log_'+file.name+'.txt')).write_text(txt.replace(chr(13)+chr(10),chr(10)),encoding='utf8')
    if r.returncode:sys.exit(txt[-3200:])
    print('Completed',file.name,round(time.time()-t,1),'seconds',flush=True)
print('All requested steps finished.')

