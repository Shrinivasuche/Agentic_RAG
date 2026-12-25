from typing import TypedDict, List
from langgraph.graph import START, END

from langchain_groq import ChatGroq
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model="")

raw_docs = [
    Document(
        page_content="""
        LangSmith is a platform created for debugging,
        monitoring, and evaluating LLM applications.

        It provides tracing capabilities for LangChain
        applications and helps developers understand
        how their AI systems behave in production.
        """,
        metadata={"source": "langsmith.txt"}
    ),
    Document(
        page_content="""
        LangChain is a framework for building applications
        powered by large language models.

        It provides tools for prompts, chains, agents,
        retrieval augmented generation, and integrations.
        """,
        metadata={"source": "langchain.txt"}
    ),
    Document(
        page_content="""
        Vector databases store embeddings and allow
        similarity search.

        They are commonly used in RAG systems to find
        relevant context for user queries.
        """,
        metadata={"source": "vector_db.txt"}
    ),
     Document(
        page_content="""
        Python is a programming language used for AI,
        machine learning, automation, and web development.

        Many AI frameworks are implemented using Python.
        """,
        metadata={"source": "python.txt"}
    )
]

splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)

docs = splitter.split_documents(raw_docs)

embedding = HuggingFaceBgeEmbeddings(model_name="")

vectorstore = Chroma.from_documents(
    docs,
    embedding=embedding,
    persist_directory="./myvectorstore"
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# Agent State
class AgentState(TypedDict):
    question: str
    rewritten_question: str
    documents: List[Document]
    generation: str
    relevance: str
    retry_count: int

# Query rewriter agent
def rewrite_query(state: AgentState):
    prompt=ChatPromptTemplate.from_template("""
    You are a query optimization agent.

    Rewrite the user question to improve retrieval from a knowledge base.

    make it more specific and semantically rich

    Question: {question}
    """)

    chain = prompt | llm

    rewritten = chain.invoke({
        "question": state['question']
    }).content
    print("\n-------------")
    print("Rewritten Query: ",rewrite_query)
    return{'rewritten_question': rewritten}

# Retrieval agent

def retrieve(state: AgentState):
    query = state['rewritten_question']

    docs = retriever.invoke(query)

    print("\n-------------")
    print("Retrieved Documents: ", docs)
    return {'documents': docs}

# Relevance Grader agent
def grade_documents(state: AgentState):
    question = state['question']
    docs = state['documents']
    context = "\n\n".join([d.page_content for d in docs])
    prompt = ChatPromptTemplate.from_template(
        """
        You are a strict relevance evaluator.

        Determine of the retrieved context is sufficient to answer the question.

        Question: {question}
        Context: {context}

        Respond only with : relevant or irrelevant.
        """
    )
    chain = prompt | llm

    result = chain.invoke({
        "question": question,
        "context": context
    })

    print("\n-------------")
    print("Relevance result: ", result)
    return {'relevance': result}

# Answer Generation agent
def generate(state: AgentState):
    context = "\n\n".join([d.page_content for d in state['documents']])

    prompt = ChatPromptTemplate.from_template(
        
        """
        You are an expert AI system designer.
        Answer the question using only the context below

        Context: {context}

        Question: {question}
        """
    )
    chain = prompt | llm
    answer = chain.invoke({
        "context": context,
        "question": state['question']
    }).content
    return {'generation': answer}
