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
    
    def load_sample_documents(self):
        """Load sample AI research documents into knowledge base"""
        
        sample_docs = [
            Document(
                page_content="""
                Artificial Intelligence (AI) is revolutionizing industries worldwide. 
                Machine learning models can now process images, text, and speech with 
                near-human accuracy. Deep learning, a subset of AI, uses neural networks 
                with multiple layers to learn complex patterns from data. Companies are 
                investing heavily in AI research and development, with applications 
                ranging from healthcare diagnostics to autonomous vehicles.
                """,
                metadata={"source": "AI Overview Document", "topic": "General AI", "date": "2026"}
            ),
            
            Document(
                page_content="""
                Large Language Models (LLMs) like GPT-4, Claude, and Gemini are built 
                using transformer architectures. They are trained on vast amounts of text 
                data and can generate human-like responses. LLMs excel at tasks like 
                summarization, translation, question answering, and code generation. 
                They power many modern AI applications including chatbots, content 
                creation tools, and research assistants.
                """,
                metadata={"source": "LLM Technical Guide", "topic": "Language Models", "date": "2026"}
            ),
            
            Document(
                page_content="""
                Retrieval Augmented Generation (RAG) combines the power of LLMs with 
                external knowledge retrieval systems. Instead of relying solely on 
                training data, RAG systems search a vector database for relevant 
                information before generating answers. This approach significantly 
                reduces hallucinations and provides more accurate, grounded responses. 
                RAG uses embeddings to convert text into high-dimensional vectors, 
                enabling semantic search. This is essential for enterprise AI applications 
                where accuracy and factual grounding are critical.
                """,
                metadata={"source": "RAG Systems Explained", "topic": "RAG", "date": "2026"}
            ),
            
            Document(
                page_content="""
                Agentic AI systems represent the next evolution in artificial intelligence. 
                Unlike traditional AI that simply responds to prompts, agentic systems can 
                make autonomous decisions and take actions to achieve goals. They use tools 
                like web search, calculators, and databases to accomplish complex tasks. 
                Multi-agent systems involve multiple AI agents with different specializations 
                collaborating together. For example, a research agent might gather information, 
                a writer agent creates content, and an editor agent reviews the output. 
                This is the future of AI automation and autonomous systems.
                """,
                metadata={"source": "Agentic AI Whitepaper", "topic": "AI Agents", "date": "2026"}
            ),
            
            Document(
                page_content="""
                Vector databases are specialized storage systems designed for AI applications. 
                They store data as high-dimensional embeddings (vectors) rather than traditional 
                rows and columns. Popular vector databases include FAISS (Facebook AI Similarity 
                Search), Chroma, Pinecone, Weaviate, and Qdrant. They enable semantic search by 
                finding similar vectors using distance metrics like cosine similarity or 
                euclidean distance. Vector databases are the backbone of modern RAG applications, 
                recommendation systems, and semantic search engines. They can handle millions of 
                vectors and return results in milliseconds.
                """,
                metadata={"source": "Vector Database Guide", "topic": "Vector Databases", "date": "2026"}
            ),
            
            Document(
                page_content="""
                LangChain is a powerful framework for building LLM-powered applications. It provides 
                tools for creating chains, agents, and memory systems. LangChain supports multiple 
                LLM providers including OpenAI, Anthropic, and HuggingFace. Key features include 
                prompt templates, output parsers, memory management, and tool integration. 
                LangChain makes it easy to build complex AI applications like chatbots, research 
                assistants, and autonomous agents. It's widely used in production applications and 
                is actively developed with a large community.
                """,
                metadata={"source": "LangChain Documentation", "topic": "Frameworks", "date": "2026"}
            ),
            
            Document(
                page_content="""
                Prompt engineering is the art and science of crafting effective instructions for 
                LLMs. Good prompts are clear, specific, and provide context. Techniques include 
                few-shot learning (providing examples), chain-of-thought prompting (asking the 
                model to show reasoning), and role-playing (giving the model a persona). Effective 
                prompt engineering can dramatically improve AI output quality. It's a critical skill 
                for AI developers and researchers working with language models.
                """,
                metadata={"source": "Prompt Engineering Best Practices", "topic": "Prompting", "date": "2026"}
            ),
            
            Document(
                page_content="""
                The future of AI includes several exciting trends: multimodal models that understand 
                text, images, and audio together; more efficient models that require less computation; 
                better reasoning capabilities approaching human-level problem solving; and improved 
                safety and alignment techniques. Agentic AI and autonomous systems will become more 
                prevalent. Edge AI will bring intelligence to devices. AI will increasingly augment 
                human capabilities in creative, analytical, and decision-making tasks across all industries.
                """,
                metadata={"source": "AI Future Trends Report", "topic": "Future of AI", "date": "2026"}
            )
        ]
        
        print("🔄 Creating vector store with sample documents...")
        self.create_vector_store(sample_docs)
        print("✅ Successfully loaded 8 AI research documents into knowledge base!")
        
        return self.vector_store