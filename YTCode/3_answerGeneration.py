from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from dotenv import load_dotenv

load_dotenv()

prsistent_directory = "db/chroma_db"

embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")

db = Chroma(
    persist_directory = 'db/chroma_db',
    embedding_function = embedding_model,
    collection_metadata = {"hnsw:space":"cosine"}
)

query = "Which island space x uses to launch the rockets?"


# here k = 3 means it is going to regreive top 3 chucks with the highest similarity scores to ther user's query.
retriever = db.as_retriever(search_kwargs={"k":3})


# you can match with highest match by chaning the score threshold. If you keep score threshold = 1 it stands for exact match
# and it is highly unlikely that it will return something. 
# retriever = db.as_retriever(
#     search_type= "similarity_score_threshold",
#     search_kwargs = {
#         "k":5,
#         "score_threshold":0.3 # only returns chunks with cosine similarity >= 0.3
#     }
# )
relevant_docs = retriever.invoke(query)

print("User Story: {query}")

print("------Conext--------")

for i, doc in enumerate(relevant_docs, 1):
    print(f"Document {i} : \n{doc.page_content}\n")



# Combining query and relevant document information.
combined_input = f"""Based on the following documents, please answer this question: {query}

Documents:
{chr(10).join([f"- {doc.page_content}" for doc in relevant_docs])}

Please provide the clear and helpful answer using only information from these documents.
If you can't find the answer in the documents, say "I don't have enough information to find the answer in the document
Do not invent the answers

"""

# create a model 

model = ChatOpenAI(model="gpt-4o")

messages = [
    SystemMessage(content="You are a helpful assistant."),
    HumanMessage(content=combined_input),

]

result = model.invoke(messages)

print("Generated Output")
print("Content Only :")
print(result.content)
