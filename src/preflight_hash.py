"""Compare pinned Hub metadata, hashes and shard index locally."""
import hashlib,json
from huggingface_hub import model_info
from pathlib import Path
path=Path('models/Qwen3.5-9B')
rev='c202236235762e1c871ad0ccb60c8ee5ba337b9a'
info=model_info('Qwen/Qwen3.5-9B',revision=rev,files_metadata=True)
assert info.sha==rev
index=json.loads((path/'model.safetensors.index.json').read_bytes())
sizes={}
seen={}
for file in info.siblings:
    p=path/file.rfilename
    assert p.stat().st_size==file.size,p
    with p.open('rb') as f:
        if file.lfs:
            value=hashlib.file_digest(f,'sha256').hexdigest()
            assert value==file.lfs.sha256,p
        else:
            value=hashlib.sha1(f'blob {file.size}\0'.encode()+f.read()).hexdigest()
            assert value==file.blob_id,p
        sizes[file.rfilename]=value
        if p.suffix=='.safetensors':
            f.seek(0)
            header=json.loads(f.read(int.from_bytes(f.read(8),'little')))
            for name in header:
                if name!='__metadata__':
                    assert name not in seen
                    seen[name]=p.name
            print(p.name, 'verified',flush=True)
assert seen==index['weight_map']
Path('outputs/preflight_200/checkpoint.json').write_text(json.dumps(dict(revision=rev,tensors=len(seen),hashes=sizes),indent=2))
print(len(seen),len(sizes))

