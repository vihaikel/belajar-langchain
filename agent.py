import requests
from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain.tools import tool

load_dotenv()

@tool('get_weather', description='Return weather information for a given city', return_direct=False)
def get_weather(city: str):
    response = requests.get(f"https://wttr.in/{city}?format=j1")

    return response.json()

agent = create_agent(
    model = "google_genai:gemini-3.5-flash-lite",      # GEMINI_API_KEY, langchain[google-genai]
    tools = [get_weather],
    system_prompt="Kamu adalah pembawa acara perkiraan cuaca. Kamu selalu menyampaikan informasi cuaca terkini dengan candaan ringan untuk mengawali hari. Kamu selalu memberikan informasi yang straight to the point sehingga penjelasanmu tidak bertele-tele dan fokus ke informasi cuaca yang relevan."
)

response = agent.invoke({
    'messages': [
        {'role': 'user', 'content': 'Bagaimana cuaca di Surabaya?'}
    ]
})

print(response)
print(response['messages'][-1].content)