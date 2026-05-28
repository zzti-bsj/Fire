from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field, model_validator

model = ChatOpenAI(
    base_url="https://open.bigmodel.cn/api/paas/v4",
    model_name="glm-4-flash",
    temperature=0.0,
    api_key="f7097109504741239a8cfe5b498e7eb1.ErCyaGX2g7iIq3or")


# Define your desired data structure.
class Joke(BaseModel):
    setup: str = Field(description="设置一个脑筋急转弯问题")
    punchline: str = Field(description="这个脑筋急转弯的答案")

    # You can add custom validation logic easily with Pydantic.
    @model_validator(mode="before")
    @classmethod
    def question_ends_with_question_mark(cls, values: dict) -> dict:
        setup = values["setup"]
        if setup[-1] not in ("?", "？"):
            raise ValueError("Badly formed question!")
        return values


# Set up a parser + inject instructions into the prompt template.
parser = PydanticOutputParser(pydantic_object=Joke)

format_instructions = parser.get_format_instructions()
print(format_instructions, end='\n\n')
prompt = PromptTemplate(
    template="用中文解答这个问题.\n{format_instructions}\n{query}\n",
    input_variables=["query"],
    partial_variables={"format_instructions": format_instructions},
)

# print(prompt,end='\n\n')

# And a query intended to prompt a language model to populate the data structure.
prompt_and_model = prompt | model
output = prompt_and_model.invoke({"query": "Tell me a joke."})
res = parser.invoke(output)

# print(res, end='\n\n')