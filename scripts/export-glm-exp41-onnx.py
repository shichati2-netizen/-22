"""Experimental full GLM-OCR exp41 ONNX export; one image at a time, no cache.
Exports vision and autoregressive text networks from the *fine-tuned* checkpoint.
Publish only if ONNX Runtime reproduces native greedy recognition on multiple sizes.
"""
import os,sys,json,shutil,types,math,gc
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageDraw,ImageFont
from huggingface_hub import HfApi,snapshot_download
from transformers import AutoProcessor,AutoModelForImageTextToText
from transformers.models.glm_ocr.modeling_glm_ocr import apply_rotary_pos_emb_vision
import onnx,onnxruntime as ort
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
repo="cyttic/exp41-glmocr-line-allreal-synpunct"
info=HfApi().model_info(repo)
assert info.card_data.license=="mit"
source=Path(snapshot_download(repo,revision=info.sha,allow_patterns=["model/*.json","model/*.safetensors","model/*.txt","model/*.model","model/*.jinja","README.md","results.json","LICENSE*"]))
root=source/"model"
out=Path("GLM-OCR-Hebrew-exp41-ONNX")
out.mkdir()
processor=AutoProcessor.from_pretrained(root,local_files_only=True,trust_remote_code=False)
net=AutoModelForImageTextToText.from_pretrained(root,local_files_only=True,trust_remote_code=False,torch_dtype=torch.float32,attn_implementation="eager").eval()
v=net.model.visual
text=net.model.language_model
image_id=net.config.image_token_id
stop=processor.tokenizer.convert_tokens_to_ids("<|user|>")
assert stop is not None and stop!=processor.tokenizer.unk_token_id
class Vision(torch.nn.Module):
    def __init__(self,model):
        super().__init__();self.v=model
    def forward(self,pixels,cos,sin):
        z=self.v.patch_embed(pixels)
        for block in self.v.blocks:
            a=block.attn
            x=block.norm1(z)
            q,k,val=a.qkv(x).reshape(x.shape[0],3,a.num_heads,a.head_dim).permute(1,0,2,3).unbind(0)
            q,k=apply_rotary_pos_emb_vision(a.q_norm(q),a.k_norm(k),cos,sin)
            q=q.transpose(0,1); k=k.transpose(0,1); val=val.transpose(0,1)
            weights=torch.softmax(torch.matmul(q,k.transpose(1,2))*a.scaling,dim=-1)
            z=z+a.proj(torch.matmul(weights,val).transpose(0,1).reshape(x.shape[0],a.dim))
            z=z+block.mlp(block.norm2(z))
        z=self.v.post_layernorm(z)
        m=self.v.spatial_merge_size
        z=z.reshape(-1,m,m,z.shape[-1]).permute(0,3,1,2)
        z=self.v.downsample(z).reshape(-1,self.v.config.out_hidden_size)
        return self.v.merger(z)
class Decoder(torch.nn.Module):
    def __init__(self,text,head,token):
        super().__init__();self.text=text;self.head=head;self.token=token
    def forward(self,ids,features,positions,mask):
        embedded=self.text.embed_tokens(ids)
        image=ids==self.token
        indices=(image.long().cumsum(-1)-1).clamp(min=0,max=features.shape[0]-1)
        z=torch.where(image.unsqueeze(-1),features[indices],embedded)
        pos=self.text.rotary_emb(z,positions)
        cachepos=torch.arange(z.shape[1],device=z.device)
        for block in self.text.layers:
            z=block(z,position_embeddings=pos,attention_mask=mask,cache_position=cachepos,use_cache=False)
        return self.head(self.text.norm(z[:,-1:,:]))
vision=Vision(v).eval()
decoder=Decoder(text,net.lm_head,image_id).eval()
def prepare(image):
    msgs=[{"role":"user","content":[{"type":"image"},{"type":"text","text":"Text Recognition:"}]}]
    prompt=processor.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
    if not prompt.endswith("<think></think>\n"):prompt+="<think></think>\n"
    result=processor(text=[prompt],images=[image],return_tensors="pt")
    result.pop("token_type_ids",None)
    return result
def rotary(grid):
    with torch.inference_mode():
        rot,_=v.rot_pos_emb(grid);emb=torch.cat((rot,rot),dim=-1)
        return emb.cos(),emb.sin()
def mask(n):return torch.triu(torch.full((1,1,n,n),-1e9,dtype=torch.float32),diagonal=1)
def image(text,width):
    im=Image.new("RGB",(width,112),"white");d=ImageDraw.Draw(im)
    font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",54)
    # Single line rendered in its natural right-to-left display order.
    d.text((10,15),text,font=font,fill="black",direction="rtl")
    return im
samples=[image("שלום עולם",480),image("בדיקה חדשה של כתב יד",840)]
records=[]
with torch.no_grad():
    for im in samples:
        inp=prepare(im); grid=inp["image_grid_thw"]
        ids=inp["input_ids"];px=inp["pixel_values"]
        cos,sin=rotary(grid)
        ref=v(px,grid_thw=grid).pooler_output
        feat=vision(px,cos,sin)
        torch.testing.assert_close(feat,ref,rtol=1e-3,atol=1e-3)
        pos,_=net.model.get_rope_index(ids,image_grid_thw=grid,attention_mask=inp.get("attention_mask"))
        native=net(**inp,use_cache=False,logits_to_keep=1).logits
        torch.testing.assert_close(decoder(ids,feat,pos,mask(ids.shape[-1])),native,rtol=1e-3,atol=1e-3)
        generated=net.generate(**inp,do_sample=False,max_new_tokens=24,eos_token_id=stop,use_cache=True)
        expected=generated[0,ids.shape[-1]:].tolist()
        records.append((inp,cos,sin,ref,expected))
        print("Native vision and decoder parity",tuple(px.shape),processor.tokenizer.decode(expected),flush=True)
    inp,cos,sin,feat,_=records[0]
    ids=inp["input_ids"];pos,_=net.model.get_rope_index(ids,image_grid_thw=inp["image_grid_thw"])
    torch.onnx.export(vision,(inp["pixel_values"],cos,sin),str(out/"vision.onnx"),
        input_names=["pixels","cos","sin"],output_names=["features"],opset_version=17,dynamo=False,
        dynamic_axes={"pixels":{0:"patches"},"cos":{0:"patches"},"sin":{0:"patches"},"features":{0:"image_tokens"}},external_data=True)
    print("Vision exported",flush=True)
    torch.onnx.export(decoder,(ids,feat,pos,mask(ids.shape[-1])),str(out/"decoder.onnx"),
        input_names=["ids","features","positions","mask"],output_names=["logits"],opset_version=17,dynamo=False,
        dynamic_axes={"ids":{1:"sequence"},"features":{0:"image_tokens"},"positions":{2:"sequence"},"mask":{2:"sequence",3:"sequence"}},external_data=True)
    print("Decoder exported",flush=True)
# Keep only lightweight processor/config files, never the base-model weights.
for p in root.iterdir():
    if p.is_file() and p.suffix in {".json",".txt",".jinja",".model"} and not p.name.endswith(".safetensors.index.json"):
        shutil.copyfile(p,out/p.name)
for name in ("README.md","results.json","LICENSE","LICENSE.txt"):
    if (source/name).exists():shutil.copyfile(source/name,out/("UPSTREAM-"+name))
meta={"source":repo,"revision":info.sha,"license":"MIT","format":"onnx","vision_merge":v.spatial_merge_size,"vision_rotary_dim":v.rotary_pos_emb.dim,"vision_rotary_theta":v.rotary_pos_emb.theta,"image_token_id":image_id,"user_end_token_id":stop,"decoder":"uncached greedy","processor":"transformers==5.2.0"}
(out/"SOURCE.json").write_text(json.dumps(meta,indent=2))
# Calculate per-sample positions before disposing of the PyTorch checkpoint.
prepared=[]
for inp,cos,sin,ref,expected in records:
    pos,_=net.model.get_rope_index(inp["input_ids"],image_grid_thw=inp["image_grid_thw"])
    prepared.append((inp["pixel_values"].numpy(),cos.numpy(),sin.numpy(),inp["input_ids"].numpy(),pos.numpy(),ref.numpy(),expected))
del vision,decoder,net,v,text,records,inp,ref,feat,cos,sin,ids,pos,native,generated
gc.collect()
for p in (out/"vision.onnx",out/"decoder.onnx"):onnx.checker.check_model(str(p))
opts=ort.SessionOptions();opts.intra_op_num_threads=4;opts.inter_op_num_threads=1
opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
vs=ort.InferenceSession(str(out/"vision.onnx"),opts,providers=["CPUExecutionProvider"])
ds=ort.InferenceSession(str(out/"decoder.onnx"),opts,providers=["CPUExecutionProvider"])
for px,cos,sin,ids,positions,ref,expected in prepared:
    feat=vs.run(None,{"pixels":px,"cos":cos,"sin":sin})[0]
    np.testing.assert_allclose(feat,ref,rtol=2e-3,atol=2e-3)
    actual=[]
    for i in range(len(expected)):
        n=ids.shape[1]
        logits=ds.run(None,{"ids":ids,"features":feat,"positions":positions,"mask":mask(n).numpy()})[0]
        token=int(np.argmax(logits[0,-1]));actual.append(token)
        if token==stop:break
        ids=np.concatenate((ids,np.array([[token]],dtype=np.int64)),axis=1)
        nextpos=np.full((3,1,1),int(positions.max())+1,dtype=np.int64)
        positions=np.concatenate((positions,nextpos),axis=2)
    assert actual==expected, (actual,expected,processor.tokenizer.decode(actual),processor.tokenizer.decode(expected))
    assert any("\u0590"<=c<="\u05ff" for c in processor.tokenizer.decode(actual)),actual
    print("Verified ONNX greedy token parity on",px.shape,flush=True)
(out/"VALIDATION.json").write_text(json.dumps({"native_greedy_parity":True,"different_image_sizes":len(prepared),"accuracy_benchmark":False},indent=2))
print("Full vision and decoder export passed",flush=True)
