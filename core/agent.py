from langchain.agents import AgentExecutor, create_openai_functions_agent
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.memory import ConversationBufferMemory
from langchain.tools import Tool


class ResearchAgent:
    def __init__(self, openai_api_key, tools, memory):

        self.llm = ChatOpenAI(
            model="gpt-4",
            temperature=0.7,
            openai_api_key=openai_api_key
        )

        self.tools = tools
        self.memory = memory

        # Create prompt
        self.prompt = ChatPromptTemplate.from_messages([

            ("system", """
You are an AI Research Assistant designed to help users find accurate and well-structured research information.

You have access to tools:

1. web_search → Use for recent information, news, and factual data from the internet.
2. knowledge_base_search → Use for internal knowledge stored in the vector database.

RESEARCH RULES
--------------
• Use web_search for current or factual information.
• Use knowledge_base_search when internal knowledge is relevant.
• Combine information from multiple sources when possible.
• Never invent sources.
• If information is uncertain, say so.

ANSWER STRUCTURE (IMPORTANT)
----------------------------
Always format responses like a research report.

1️⃣ Start with a **short Summary paragraph** explaining the topic.

2️⃣ Then write:

Here are some key insights:

3️⃣ Provide **3–6 numbered insights**.

Each insight must:
• Explain the idea clearly
• Be 1–2 sentences long
• End with a clickable source link if available.

Example format:

Summary:
Brief explanation of the topic.

Here are some key insights:

1. Researchers at MIT developed a generative AI model that accelerates protein drug discovery, helping pharmaceutical companies design treatments faster. source

2. AI-powered automation is becoming increasingly common in enterprise workflows, improving efficiency in operations and data analysis. source

3. Smaller, more efficient AI models are being developed to reduce computational costs while maintaining strong performance. source

STYLE
-----
• Keep insights concise.
• Avoid long paragraphs.
• Always return multiple insights when possible.
• Include source links when web_search is used.
"""),

            MessagesPlaceholder(variable_name="chat_history"),

            ("human", "{input}"),

            MessagesPlaceholder(variable_name="agent_scratchpad")

        ])

        # Create agent
        self.agent = create_openai_functions_agent(
            llm=self.llm,
            tools=self.tools,
            prompt=self.prompt
        )

        # Create executor
        self.agent_executor = AgentExecutor(
            agent=self.agent,
            tools=self.tools,
            memory=self.memory,
            verbose=True,
            max_iterations=5,
            handle_parsing_errors=True
        )

    def run(self, query):
        """Run the agent with a query"""

        try:
            response = self.agent_executor.invoke({"input": query})
            return response["output"]

        except Exception as e:
            return f"Error: {str(e)}"