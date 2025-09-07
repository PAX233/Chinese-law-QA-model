MODEL_NAME = './model/Qwen2.5-1.5B-Instruct'
RAG_MODEL_NAME = './model/bge-base-zh'
DATA_PATH = './data'
FAISS_PATH = './faiss'
OUTPUT_PATH = './output'
ONLINE_MODEL = "Qwen2.5-32b-instruct"
BASE_URL = "https://api.siliconflow.cn/v1"
API_KEY = "sk-wcuexahxjfmhndhwvwrjivllqmcggoxyulblqqjiywzhspgp"

from pydantic import BaseModel, Field
from langchain.output_parsers import JsonOutputParser
from langchain_openai import ChatOpenAI


class Crime(BaseModel):
    罪名: list[str] = Field(description="罪名")
    罚金:int=Field(description="罚款金额")
    犯罪嫌疑人:list[str]=Field(description="犯罪分子")
    是否死刑:bool=Field(description="是否死刑")
    有期徒刑:int=Field(description="刑期")
    是否无期:bool=Field(description="是否无期徒刑")

parser = JsonOutputParser(pydantic_object=Crime)

llm = ChatOpenAI(
    model = ONLINE_MODEL,
    base_url = BASE_URL,
    api_key = API_KEY
    )