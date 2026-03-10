---
title: Research Assistant Agent
emoji: 🔎
colorFrom: blue
colorTo: purple
sdk: streamlit
app_file: app.py
pinned: false
---

# 🔍 Research Assistant Agent

An intelligent research assistant powered by LangChain, GPT-4, and web search capabilities.

## Features

- 🔍 Real-time web search integration
- 🤖 GPT-4 powered intelligent responses
- 💬 Conversational memory
- 📚 Source citation
- 🎨 Clean, modern UI

research-assistant-agent/
│
├── app.py # Streamlit frontend
├── core/
│ ├── agent.py # LangChain agent logic
│ ├── tools.py # Web search + RAG tools
│ ├── memory.py # Conversation memory
│ └── vector_store.py # Chroma vector database
│
├── data/ # Optional knowledge base docs
├── requirements.txt # Project dependencies
├── .gitignore
└── README.md

## Tech Stack

- **Framework:** LangChain
- **LLM:** OpenAI GPT-4
- **Search:** SerpAPI
- **Frontend:** Streamlit
- **Language:** Python 3.9+

## Installation

1. Clone the repository
```bash
git clone <https://github.com/ajaysathriai-afk/Research-assistant-agent>
cd research-assistant-agent
```

2. Create virtual environment
```bash
python3 -m venv venv
source venv/bin/activate
```

3. Install dependencies
```bash
pip install -r requirements.txt
```

4. Create .env file
```bash
OPENAI_API_KEY=your_key_here
SERPAPI_API_KEY=your_key_here
```

5. Run the app
```bash
streamlit run app.py
```

## Usage

1. Enter your research question in the chat
2. Agent will search the web for information
3. Receive comprehensive answer with sources
4. Ask follow-up questions

## Live Demo

[https://ajaysathri-research-assistant-agent.hf.space/]

## Author

Ajay Kumar Sathri
- LinkedIn: [your-profile]
- GitHub: [your-github]

## License

MIT
