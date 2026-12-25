from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.tools import create_retriever_tool

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(model = "gemini-embedding-001")

texts = [
    'I love apples.',
    'I enjoy oranges.',
    'I think pears taste very good.',
    'I hate bananas.',
    'I dislike raspberries.',
    'I despise mango.',
    'I love linux.',
    'I hate windows.'
]

vectore_store = InMemoryVectorStore.from_texts(texts, embedding=embeddings)

print(vectore_store.similarity_search('What fruits dose the person like?', k=3))
print(vectore_store.similarity_search('What fruit does the person hate?', k=3))

# Retriever akan mengambil top 3 dari vector_store
retriever = vectore_store.as_retriever(search_kwargs={'k': 3})

# Membuat retriever tool
retriever_tool = create_retriever_tool(retriever, name='kb_search', description='Search the small product / fruit knowledge base for information.')

agent = create_agent(
    model = 'google_genai:gemini-3.5-flash-lite',
    tools = [retriever_tool],
    system_prompt=(
        "You are a helpful assistant. For questions about Macs, Apples or Laptops, "
        "first call the kb_search tool to retrieve context, then answer succinctly. Maybe you have to use it multiple times before answering."
    )
)

# Meminta jawaban agent
response = agent.invoke({
    "messages": [{"role": "user", "content": "What three fruits does the person like and what three fruits does the person hate?"}]
})

print(response)
print(response["messages"][-1].content)