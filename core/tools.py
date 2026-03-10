from langchain.tools import Tool
from langchain_community.utilities import SerpAPIWrapper
import requests
from bs4 import BeautifulSoup
from core.vector_store import VectorStoreManager


class ResearchTools:

    def __init__(self, serpapi_key, openai_key):

        self.search = SerpAPIWrapper(serpapi_api_key=serpapi_key)

        # Initialize vector store manager
        self.vector_manager = VectorStoreManager(openai_key)


    def web_search_tool(self):
        """Web search tool for current information"""

        return Tool(
            name="web_search",
            description="Search the web for current information, news, and facts.",
            func=self.search.run
        )


    def knowledge_base_tool(self):
        """Search internal knowledge base (RAG)"""

        def search_kb(query):

            results = self.vector_manager.similarity_search(query)

            if not results:
                return "No relevant documents found in knowledge base."

            return "\n".join([doc.page_content for doc in results])

        return Tool(
            name="knowledge_base_search",
            description="Search internal knowledge base documents for relevant research information.",
            func=search_kb
        )


    def get_webpage_content(self, url):
        """Fetch and parse webpage content"""

        try:

            response = requests.get(url, timeout=10)

            soup = BeautifulSoup(response.content, 'html.parser')

            for script in soup(["script", "style"]):
                script.decompose()

            text = soup.get_text()

            lines = (line.strip() for line in text.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            text = ' '.join(chunk for chunk in chunks if chunk)

            return text[:5000]

        except Exception as e:
            return f"Error fetching webpage: {str(e)}"