from dataclasses import dataclass
from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain.agents.middleware import ModelRequest, ModelResponse, dynamic_prompt

load_dotenv()

@dataclass
class Context:
    user_role: str

@dynamic_prompt
def user_role_based_prompt(request: ModelRequest) -> str:
    user_role = request.runtime.context.user_role

    base_prompt = 'Kamu adalah asisten yang sangat ahli dan ramah.'

    match user_role:
        case 'ahli':
            return f'{base_prompt}. Tambahkan detail teknikal dalam responmu'
        case 'pemula':
            return f'{base_prompt}. Pastikan penjelasanmu singkat dan basic. Kurangi istilah teknis.'
        case 'bayi':
            return f'{base_prompt}. Jelaskan seperti kamu berbicara dengan anak 5 tahun.'
        case _:
            return base_prompt

agent = create_agent(
    model = 'google_genai:gemini-3.5-flash-lite',
    middleware = [user_role_based_prompt],
    context_schema = Context
)

response = agent.invoke({
    'messages': [{"role": "user", "content": "Jelaskan ML Engineer dan Data Scientist."}]
}, context = Context(user_role="pemula"))

print(response['messages'][-1].content)