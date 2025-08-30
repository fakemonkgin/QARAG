import os
from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv(),override=True)

# %%
def load_document(file):
    import os
    name, extension = os.path.splitext(file)

    if extension == ".pdf":
        from langchain.document_loaders import PyPDFLoader
        print(f"Loading {file}")
        loader = PyPDFLoader(file)
    elif extension == ".docx":
        from langchain.document_loaders import Docx2txtLoader
        print(f"Loading {file}")
        loader = Docx2txtLoader(file)
    else:
        print("Document format is not supported!")
        return None
    
    data = loader.load()
    return data

def load_from_wikipedia(query, lang="en"):
    from langchain.document_loaders import WikipediaLoader
    loader = WikipediaLoader(query=query,lang=lang, load_max_docs=2)
    data = loader.load()
    return data
    

# %%
def chunk_data(data):
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=256, chunk_overlap=0)
    chunks = text_splitter.split_documents(data)
    return chunks

# %% [markdown]
# ### Embedding and Uploading to a Vector Database(Pinecone)

# %%
# index_name 是 Pinecone 里向量数据库的索引名称（index name）。
def insert_or_fetch_embeddings(index_name, chunks):
    import pinecone
    from langchain_pinecone import PineconeVectorStore
    import google.generativeai as genai
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    from pinecone import ServerlessSpec

    pc = pinecone.Pinecone()
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/text-embedding-004",
        google_api_key=os.getenv("GOOGLE_API_KEY")  # 确保在.env文件中设置
    )
    if index_name in pc.list_indexes().names():
        print(f"Index {index_name} already exists", end="")
        vector_store = PineconeVectorStore(index_name,embeddings)
    else:
        print(f"Creating index {index_name} and embeddings", end="")
        pc.create_index(
            name=index_name,
            dimension=768,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1")
        )
        vector_store = PineconeVectorStore.from_documents(chunks, embeddings, index_name=index_name)

        return vector_store

# %%
def delete_pinecone_index(index_name="all"):
    import pinecone
    pc = pinecone.Pinecone()
    if index_name == "all":
        indexes = pc.list_indexes().names()
        for index in indexes:
            pc.delete_index(index)
    else:
        pc.delete_index(index_name)

# %% [markdown]
# ### Running code

# %%
data = load_document("us_constitution.pdf")
len(data)

# %%
data = load_from_wikipedia("GPT-4")
print(data[0].page_content)

# %%
chunks = chunk_data(data)
len(chunks)

# %%
delete_pinecone_index()

# %%
index_name = "askadocument"
vector_store = insert_or_fetch_embeddings(index_name, chunks)

# %% [markdown]
# ### Asking and Getting answers

# %%
def ask_and_get_answer(vector_store, q):
    from langchain.chains import RetrievalQA
    from langchain_google_genai import ChatGoogleGenerativeAI
    
    # 使用Google Gemini替换ChatOpenAI
    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",  # 免费模型
        temperature=1,
        google_api_key=os.getenv("GOOGLE_API_KEY")
    )
    
    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k":3})
    chain = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=retriever)
    answer = chain.invoke(q)  # 注意这里要传入问题q
    return answer

# %%
q = "what is the whole document about?"
answer = ask_and_get_answer(vector_store,q)

# %%
import time
i = 1
print("Write quit or Exit to quit")
while True:
    q = input("Question #{i}: ")
    i = i + 1
    if q.lower() in ["quit","exit"]:
        print("exitting")
        time.sleep(2)
        break
    answer = ask_and_get_answer(vector_store, q)
    print(answer)

# %%
delete_pinecone_index()

# %%
data = load_from_wikipedia("ChatGPT","ro")
chunks = chunk_data(data)
index_name = "chatgpt"
vector_store = insert_or_fetch_embeddings(index_name,chunks)

# %% [markdown]
# ### Using Chroma as a Vector DB
# 

# %%
# pip install chromadb

# %%
def create_embeddings_chroma(chunks, persist_directory="./chroma_db"):
    from langchain_community.vectorstores import Chroma
    from langchain_openai import OpenAIEmbeddings

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small", dimensions=1536)
    vector_store = Chroma.from_documents(chunks,embeddings,persist_directory=persist_directory)

    return vector_store

def load_embeddings_chroma(persist_directory="./chroma_db"):
    from langchain_community.vectorstores import Chroma
    from langchain_openai import OpenAIEmbeddings

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small", dimensions=1536)
    vector_store = Chroma(persist_directory=persist_directory,embedding_function=embeddings)
    return vector_store
    

# %%
data = load_document("Files/us_constitution.pdf") # load data
chunks = chunk_data(data) # chunk
vector_store = create_embeddings_chroma(chunks) # embedding

# %%
q = "what is XXXX?"
answer = ask_and_get_answer(vector_store,q)

# %%
db = load_embeddings_chroma()
q = "how......"
answer = ask_and_get_answer(vector_store,q)

# %% [markdown]
# ### Adding memory（chat history） to the RAG system

# %%
from langchain.chains import ConversationalRetrievalChain
from langchain_openai import ChatOpenAI
from langchain.memory import ConversationBufferMemory

llm = ChatOpenAI(model_name="gpt-4-turbo-preview", temperature=0)
retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k":5})
memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

crc = ConversationalRetrievalChain.from_llm(
    llm=llm,
    retriever=retriever,
    memory=memory,
    chain_type="stuff",
    verbose=True
)

# %%
def ask_question(q,chain):
    result = chain.invoke({"question":q})
    return result

# %%
data = load_document("Files/us_constitution.pdf")  # load data
chunks = chunk_data(data) # chunk
vector_store = create_embeddings_chroma(chunks) # embedding

# %% [markdown]
# ### Using a custom prompt

# %%
from langchain.chains import ConversationalRetrievalChain
from langchain_openai import ChatOpenAI
from langchain.memory import ConversationBufferMemory
from langchain.prompts import ChatPromptTemplate, HumanMessagePromptTemplate, SystemMessagePromptTemplate

llm = ChatOpenAI(model_name="gpt-4-turbo-preview", temperature=0)
retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k":5})
memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

### 字符串前面的 r 表示 原始字符串（raw string）。它的作用是：不对反斜杠 \ 进行转义，把字符串内容原样保留。例如 \n 不会被解释为换行，而是当作 \ 和 n 两个普通字符。
system_template = r'''
Use the following context to answer question
If you don't find the answer in the provided context, just respond I don't know

Context:```{context}```
'''

user_template = '''
Question:```{question}```
Chat History:```{chat_history}```
'''

messages = [
    SystemMessagePromptTemplate.from_template(system_template),
    HumanMessagePromptTemplate.from_template(user_template)
]

qa_prompt = ChatPromptTemplate.from_messages(messages)

crc = ConversationalRetrievalChain.from_llm(
    llm=llm,
    retriever=retriever,
    memory=memory,
    chain_type="stuff",
    combine_docs_chain_kwargs={"prompt":qa_prompt},
    verbose=True
)

# %%
db = load_embeddings_chroma()

# %%
q = "when was bill gates born?"
result = ask_question(q,crc)
print(result["answer"])









