"""Measure text layout without allocating full weights. One CUDA layer, inference only."""
import json,torch,bitsandbytes as bnb
from safetensors import safe_open
from transformers import Qwen3_5ForCausalLM,Qwen3_5TextConfig
from peft import LoraConfig,get_peft_model,prepare_model_for_kbit_training
from .preflight import ROOT,MODEL,save
M=2**20
config=Qwen3_5TextConfig.from_pretrained(MODEL,local_files_only=True)
with torch.device("meta"):
    model=Qwen3_5ForCausalLM(config).bfloat16()
    state={k:list(v.shape) for k,v in model.state_dict().items()}
    linears=[m for m in model.modules() if isinstance(m,torch.nn.Linear) and m is not model.lm_head]
    q=sum(m.weight.numel() for m in linears)
    total=sum(p.numel() for p in model.parameters())
    tables=model.lm_head.weight.numel()+model.model.embed_tokens.weight.numel()
    assert model.lm_head.weight is not model.model.embed_tokens.weight
    model.is_loaded_in_4bit=True
    prepare_model_for_kbit_training(model,use_gradient_checkpointing=False)
    assert model.lm_head.weight.dtype==model.model.embed_tokens.weight.dtype==torch.float32
    model.is_loaded_in_4bit=False
    model=get_peft_model(model,LoraConfig(task_type='CAUSAL_LM',r=16,lora_alpha=32,lora_dropout=0.05,target_modules='all-linear',bias='none'))
    train=sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert all(p.dtype==torch.float32 for p in model.parameters() if p.requires_grad)
    assert sum('lora_A' in n for n,p in model.named_parameters())==len(linears)
free,cap=torch.cuda.mem_get_info()
floor=(q/2+4*(total-q+train))/M
out=dict(device=torch.cuda.get_device_name(),cuda=torch.version.cuda,bf16=torch.cuda.is_bf16_supported(),capacity_MiB=cap/M,free_MiB=free/M,
         parameters=total,linear_modules=len(linears),nf4_weights=q,adapter_parameters=train,
         tables_fp32_MiB=tables*4/M,adapter_MiB=train*4/M,minimum_MiB=floor,half_tables_minimum_MiB=floor-tables*2/M)
print(out,flush=True)
save(ROOT/'layout.json',out)
headers={}
for file in MODEL.glob('*.safetensors'):
    with safe_open(file,framework='pt') as f:
        for k in f.keys():
            headers[k.replace('model.language_model.','model.')]=f.get_slice(k).get_shape()
assert all(headers.get(k)==v for k,v in state.items()),[k for k,v in state.items() if headers.get(k)!=v][:8]
out['matched_text_tensors']=len(state)
key='model.language_model.layers.0.mlp.gate_proj.weight'
file=json.loads((MODEL/'model.safetensors.index.json').read_bytes())['weight_map'][key]
assert free>600*M and out['bf16']
with torch.inference_mode(),safe_open(MODEL/file,framework='pt') as f:
    weight=f.get_tensor(key)
    layer=bnb.nn.Linear4bit(weight.shape[1],weight.shape[0],bias=False,compute_dtype=torch.bfloat16,compress_statistics=True,quant_type='nf4').bfloat16()
    layer.weight.copy_(weight)
    torch.cuda.reset_peak_memory_stats()
    layer.cuda()
    y=layer(torch.ones((1,1,weight.shape[1]),device='cuda',dtype=torch.bfloat16))
    assert y.isfinite().all()
    out.update(cuda_probe=key,output_shape=list(y.shape),probe_peak_MiB=torch.cuda.max_memory_allocated()/M)
save(ROOT/'memory.json',out)
print(out)
