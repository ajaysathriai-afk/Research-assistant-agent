from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

class VectorStoreManager:
    def __init__(self, openai_api_key):
        self.embeddings = OpenAIEmbeddings(openai_api_key=openai_api_key)
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        self.vector_store = None
    
    def create_vector_store(self, documents):
        """Create vector store from documents"""
        # Split documents
        splits = self.text_splitter.split_documents(documents)
        
        # Create vector store
        self.vector_store = Chroma.from_documents(
            documents=splits,
            embedding=self.embeddings,
            persist_directory="./chroma_db"
        )
        
        return self.vector_store
    
    def add_documents(self, documents):
        """Add more documents to existing vector store"""
        if self.vector_store is None:
            return self.create_vector_store(documents)
        
        splits = self.text_splitter.split_documents(documents)
        self.vector_store.add_documents(splits)
        
        return self.vector_store
    
    def similarity_search(self, query, k=3):
        """Search for similar documents"""
        if self.vector_store is None:
            return []
        
        return self.vector_store.similarity_search(query, k=k)
