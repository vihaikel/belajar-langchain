import requests
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import AIMessage, HumanMessage, SystemMessage

load_dotenv()

model = init_chat_model(
    model = 'google_genai:gemini-3.5-flash-lite',
    temperature = 0.1
)

conversation = [
    SystemMessage('You are a helpful assistant for questions regarding programming'),
    HumanMessage('What is python?'),
    AIMessage('Python is an interpreted programming language.'),
    HumanMessage('Who invented it?')
]

response = model.invoke(conversation)

print(response)
print(response.content)