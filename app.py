import streamlit as st
from dotenv import load_dotenv
import os
from core.agent import ResearchAgent
from core.tools import ResearchTools
from core.vector_store import VectorStoreManager
from langchain.memory import ConversationBufferMemory

# Load environment variables
load_dotenv()

# Page config
st.set_page_config(
    page_title="Research Assistant Agent",
    page_icon="🔍",
    layout="wide"
)

# Title
st.title("🔍 Research Assistant Agent")
st.markdown("*Ask me anything and I'll research it for you!*")

# Initialize session state
if 'messages' not in st.session_state:
    st.session_state.messages = []

if 'agent' not in st.session_state:
    # Get API keys
    openai_key = os.getenv("OPENAI_API_KEY")
    serpapi_key = os.getenv("SERPAPI_API_KEY")
    
    # Initialize tools
    research_tools = ResearchTools(serpapi_key, openai_key)
    tools = [
        research_tools.web_search_tool(),
        research_tools.knowledge_base_tool()
    ]
    
    # Initialize memory
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True
    )
    
    # Initialize agent
    st.session_state.agent = ResearchAgent(openai_key, tools, memory)

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("What would you like to research?"):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Get agent response
    with st.chat_message("assistant"):
        with st.spinner("🔍 Researching..."):
            response = st.session_state.agent.run(prompt)
            st.markdown(response)
    
    # Add assistant message
    st.session_state.messages.append({"role": "assistant", "content": response})

# Sidebar
with st.sidebar:
    st.header("About")
    st.markdown("""
    This Research Assistant uses:
    - 🤖 **LangChain Agents** for orchestration
    - 🔍 **Web Search** for current information
    - 💬 **GPT-4** for intelligent responses
    - 🧠 **Memory** to maintain context
    
    Ask me anything and I'll find the answer!
    """)
    
    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# Footer
st.markdown("---")
st.markdown("Built with LangChain, OpenAI GPT-4, and Streamlit | © 2026 Ajay Kumar Sathri")
