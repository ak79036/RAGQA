import streamlit as st
import os
from langchain_groq import ChatGroq
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains.combine_documents import create_stuff_documents_chain ## it is used to combine the documents into a single string before passing it to the llm
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain  ## it is used to create a retrieval chain that retrieves relevant documents based on the user's query
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFDirectoryLoader
from  dotenv import load_dotenv
load_dotenv()

os.environ["LANGSMITH_API_KEY"] = os.getenv("LANGSMITH_API_KEY")
os.environ["LANGSMITH_TRACING"] = os.getenv("LANGSMITH_TRACING")
os.environ["LANGSMITH_PROJECT"] = os.getenv("LANGSMITH_PROJECT")
os.environ["LANGSMITH_ENDPOINT"] = os.getenv("LANGSMITH_ENDPOINT")
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")

gemini_embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")  ## uses the Google Generative AI embedding model
llm =ChatGroq(model_name="openai/gpt-oss-120b",groq_api_key=os.getenv("GROQ_API_KEY"),temperature=0.7,max_tokens=150)
prompt =ChatPromptTemplate.from_template(
     """
    Answer the questions based on the provided context only.
    Please provide the most accurate response based on the question
    <context>
    {context}
    </context>
    Question:{input}

     """
)

def create_vector_embedding():
    if "vectors" not in st.session_state:
        st.session_state.embeddings=gemini_embeddings
        st.session_state.loader=PyPDFDirectoryLoader("RagQA/researchpapers")  ## Data Ingestion step where we load the PDF files from the specified directory
        st.session_state.docs=st.session_state.loader.load() ## Documents are loaded and stored in the session state
     #    st.write("Docs Loaded:", len(st.session_state.docs))
     #    # SHOW DOCS
       # st.write(st.session_state.docs)
        st.session_state.text_splitter=RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)
        st.session_state.final_documents=st.session_state.text_splitter.split_documents(st.session_state.docs)
        st.session_state.vectors=FAISS.from_documents(st.session_state.final_documents,st.session_state.embeddings)

st.title("RAG QA System with Groq and Google Gemini Embeddings")
user_prompt =st.text_input("Enter your query from the research papers:")

if st.button("Document Embedding"):
    create_vector_embedding()
    st.write("Vector Database is ready")

import time
if user_prompt:
    document_chain = create_stuff_documents_chain(llm,prompt)
    retriver= st.session_state.vectors.as_retriever()
    retriever_chain=create_retrieval_chain(retriver,document_chain)
    
    start=time.process_time()
    response=retriever_chain.invoke({"input":user_prompt})
    print(f"Response time: {time.process_time()-start}")

    st.write(response['answer'])
    
    ## with a streamlit expander we can show the source of the retrieved documents
    with st.expander("Document similarity Search"):
        for i,doc in enumerate(response['context']):
            st.write(doc.page_content)
            st.write('-------------------------')









