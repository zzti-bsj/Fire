import outlines
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

outlines.from_openai()

model = outlines.from_transformers(
    AutoModelForCausalLM.from_pretrained(MODEL_NAME, device_map="auto"),
    AutoTokenizer.from_pretrained(MODEL_NAME)
)


# example1
from typing import Literal

sentiment = model(
    "Classify the sentiment: 'The battery life is incredible but the screen is too dim.",
    Literal["Positive", "Negitive", "Mixed"]
)

print(sentiment)


# example2
