"""
outlines针对本地模型以及支持结构化输出(response_format参数)的openai api；
"""
import outlines
import openai
from typing import Literal

from pydantic import BaseModel

# create a model
class Sentiment(BaseModel):
    sentiment: Literal["Positive", "Negitive", "Mixed"]

client = openai.OpenAI(
    base_url="https://open.bigmodel.cn/api/paas/v4",
    api_key='f7097109504741239a8cfe5b498e7eb1.ErCyaGX2g7iIq3or'
)

model = outlines.from_openai(
    client,
    "glm-4-flash"
)


# example1
sentiment = model(
    "Classify the sentiment: 'The battery life is incredible but the screen is too dim.'",
    Sentiment
)

print("这是结果：", sentiment)