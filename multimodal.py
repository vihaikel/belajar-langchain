from base64 import b64encode

from dotenv import load_dotenv

from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage

load_dotenv()

model = init_chat_model('google_genai:gemini-3.5-flash-lite')

message = HumanMessage(
    content = [
        {'type': 'text', 'text': 'Jelaskan isi gambar ini!'},
        {
            'type': 'image',
            'base64': b64encode(open('logo.png', 'rb').read()).decode(),
            'mime_type': 'image/png'
        }
    ]
)
response = model.invoke([message])

print(response.content)