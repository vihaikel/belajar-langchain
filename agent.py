from dataclasses import dataclass

import requests
from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain.tools import tool, ToolRuntime
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()

@dataclass
class Context:
    user_id: str

@dataclass
class ResponseFormat:
    summary: str
    temperature_celcius: float
    temperature_fahrenheit: float
    humidity: float

@tool('get_weather', description='Return weather information for a given city', return_direct=False)
def get_weather(city: str):
    response = requests.get(f"https://wttr.in/{city}?format=j1")

    return response.json()

@tool('locate_user', description="Cari kota dari user berdasarkan konteks yang diberikan")
def locate_user(runtime: ToolRuntime[Context]):
    match  runtime.context.user_id:
        case 'ABC123':
            return 'Surabaya'
        case 'JMK666':
            return 'Ngawi'
        case 'JWA456':
            return 'Malang'
        case _:
            return 'Tidak Diketahui'

model = init_chat_model('google_genai:gemini-3.5-flash-lite', thinking_level="low")

# Mengingat konteks chat
checkpointer = InMemorySaver()

agent = create_agent(
    model = model,
    tools = [get_weather, locate_user],
    system_prompt = "Kamu adalah asisten yang menyampikan cuaca hari ini. Kamu selalu menyampaikan informasi cuaca terkini dengan candaan ringan untuk mengawali hari. Kamu selalu memberikan informasi yang straight to the point sehingga penjelasanmu tidak bertele-tele dan fokus ke informasi cuaca yang relevan.",
    context_schema = Context,
    response_format = ResponseFormat,
    checkpointer = checkpointer 
)

config = {'configurable': {'thread_id': '1'}}

response = agent.invoke({
    'messages': [
        {'role': 'user', 'content': 'Bagaimana cuacanya?'}
    ]},
    config = config,
    context = Context(user_id='ABC123')
)

# print(response)
print(response['structured_response'])
print(response['structured_response'].summary)
print(response['structured_response'].temperature_celcius)