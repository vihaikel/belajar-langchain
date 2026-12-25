from dotenv import load_dotenv

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(model = "gemini-embedding-001")

texts = [
    'Apple makes very good computers.',
    'I believe Apple is innovative!',
    'I love apples.',
    'I am a fan of MacBooks.',
    'I enjoy oranges.',
    'I like Lenovo Thinkpads.',
    'I think pears taste very good.'
]

vectore_store = InMemoryVectorStore.from_texts(texts, embedding=embeddings)

# print(vectore_store.similarity_search('Apples are my favorite food.', k=7))
print(vectore_store.similarity_search('Linux is a great operating system', k=7))