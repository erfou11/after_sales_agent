"""第 3 站：百炼 Embedding 批量向量化模块（请亲手实现 embed_texts）。"""
from openai import OpenAI
from app.config import settings

# TODO: 1. 初始化同步 OpenAI 客户端（复用 settings.llm_api_key 和 settings.llm_base_url）
client=OpenAI(api_key=settings.llm_api_key,base_url=settings.llm_base_url)

# TODO: 2. 实现 embed_texts(texts: list[str], batch_size: int = 10) -> list[list[float]]
def embed_texts(texts:list[str],batch_size:int=10)->list[list[float]]:
    result=[]
  
    for i in range(0,len(texts),batch_size):
        batch=texts[i:i+batch_size]
        res=client.embeddings.create(model=settings.embedding_model,input=batch,dimensions=settings.embedding_dim)
        for j in res.data:
            result.append(j.embedding) 
            
    
       
    return result