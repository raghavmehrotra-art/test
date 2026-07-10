from langchain.prompts import PromptTemplate
from langchain.llms import OpenAI
from langchain.chains import LLMChain

llm = OpenAI(
    temperature=0.7,
    openai_api_key="YOUR_API_KEY"
)

prompt = PromptTemplate(
    input_variables=["topic"],
    template="Write a short paragraph about {topic}"
)

chain = LLMChain(
    llm=llm,
    prompt=prompt
)

result = chain.run(
    "Artificial Intelligence"
)

print(result)