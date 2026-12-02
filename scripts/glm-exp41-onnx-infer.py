"""Local ONNX GLM-OCR Hebrew exp41, one line per call; no cloud."""
import os
os.environ["HF_HUB_OFFLINE"]="1"
os.environ["TRANSFORMERS_OFFLINE"]="1"
from pathlib import Path
import json,sys
import numpy as np
import onnxruntime as ort
from PIL import Image
from transformers import AutoProcessor
class Recognizer:
    def __init__(self,root):
        root=Path(root)
        self.meta=json.loads((root/"SOURCE.json").read_text())
        assert self.meta["source"]=="cyttic/exp41-glmocr-line-allreal-synpunct" and self.meta["format"]=="onnx"
        self.processor=AutoProcessor.from_pretrained(root,local_files_only=True,trust_remote_code=False)
        options=ort.SessionOptions()
        options.intra_op_num_threads=4
        options.inter_op_num_threads=1
        options.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        self.vision=ort.InferenceSession(str(root/"vision.onnx"),options,providers=["CPUExecutionProvider"])
        self.decoder=ort.InferenceSession(str(root/"decoder.onnx"),options,providers=["CPUExecutionProvider"])
    def recognize_ids(self,image,max_tokens=160):
        image=image.convert("RGB")
        image=image.resize((max(1,round(image.width*112/image.height)),112),Image.Resampling.LANCZOS)
        messages=[{"role":"user","content":[{"type":"image"},{"type":"text","text":"Text Recognition:"}]}]
        prompt=self.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        if not prompt.endswith("<think></think>\n"):prompt+="<think></think>\n"
        inp=self.processor(text=[prompt],images=[image],return_tensors="np")
        grid=np.asarray(inp["image_grid_thw"],dtype=np.int64)
        assert grid.shape==(1,3)
        t,h,w=map(int,grid[0]);m=self.meta["vision_merge"];dim=self.meta["vision_rotary_dim"]
        assert t==1 and h%m==w%m==0
        y,x=np.meshgrid(np.arange(h),np.arange(w),indexing="ij")
        order=lambda a:a.reshape(h//m,m,w//m,m).transpose(0,2,1,3).reshape(-1)
        idx=np.stack((order(y),order(x)),axis=-1)
        inv=1.0/(self.meta["vision_rotary_theta"]**(np.arange(0,dim,2,dtype=np.float32)/dim))
        freq=(idx[...,None]*inv).reshape(h*w,-1).astype(np.float32)
        freq=np.concatenate((freq,freq),axis=-1)
        feat=self.vision.run(None,{"pixels":np.asarray(inp["pixel_values"],dtype=np.float32),"cos":np.cos(freq),"sin":np.sin(freq)})[0]
        ids=np.asarray(inp["input_ids"],dtype=np.int64)
        found=np.flatnonzero(ids[0]==self.meta["image_token_id"])
        nimg=h//m*w//m
        assert len(found)==nimg and len(feat)==nimg and np.array_equal(found,np.arange(found[0],found[0]+nimg))
        a=int(found[0]);b=a+nimg
        prefix=np.tile(np.arange(a),(3,1))
        gy,gx=np.meshgrid(np.arange(h//m),np.arange(w//m),indexing="ij")
        vision=np.stack((np.zeros(nimg,dtype=np.int64),gy.reshape(-1),gx.reshape(-1)))+a
        tail=np.tile(np.arange(ids.shape[1]-b)+vision.max()+1,(3,1))
        pos=np.concatenate((prefix,vision,tail),axis=1)[:,None,:].astype(np.int64)
        result=[]
        for _ in range(max_tokens):
            n=ids.shape[1]; mask=np.triu(np.full((1,1,n,n),-1e9,dtype=np.float32),k=1)
            logits=self.decoder.run(None,{"ids":ids,"features":feat,"positions":pos,"mask":mask})[0]
            token=int(np.argmax(logits[0,-1]));result.append(token)
            if token==self.meta["user_end_token_id"]:break
            ids=np.concatenate((ids,np.array([[token]],dtype=np.int64)),axis=1)
            pos=np.concatenate((pos,np.full((3,1,1),int(pos.max())+1,dtype=np.int64)),axis=2)
        return result
    def recognize(self,image,max_tokens=160):
        return self.processor.tokenizer.decode(self.recognize_ids(image,max_tokens),skip_special_tokens=True).strip()
if __name__=="__main__":
    print(Recognizer(sys.argv[1]).recognize(Image.open(sys.argv[2])))
