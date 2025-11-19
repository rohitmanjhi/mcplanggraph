from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.prebuilt import create_react_agent
from langchain_groq import ChatGroq
from httpx import ConnectError

from dotenv import load_dotenv
load_dotenv()

import asyncio

async def main():
    client = MultiServerMCPClient(
        {
            "math": {
                "command": "python",
                "args": ["mathserver.py"],  # Ensure correct absolute path
                "transport": "stdio",
            },
            "weather": {
                "url": "http://localhost:8000/mcp",  # Ensure server is running here
                "transport": "streamable_http",
            },
        }
    )

    import os
    os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")

    try:
        tools = await client.get_tools()
    except ConnectError as e:
        print("Connection error while fetching tools:", e)
        tools = []  # Assign an empty list or a default value

    model = ChatGroq(model="llama-3.3-70b-versatile")
    agent = create_react_agent(model, tools)

    try:
        math_response = await agent.ainvoke(
            {"messages": [{"role": "user", "content": "what's (3 + 5) x 12?"}]}
        )
        print("Math response:", math_response['messages'][-1].content)
    except Exception as e:
        print("Error during math tool invocation:", e)

    try:
        weather_response = await agent.ainvoke(
            {"messages": [{"role": "user", "content": "what is the weather in California?"}]}
        )
        print("Weather response:", weather_response['messages'][-1].content)
    except Exception as e:
        print("Error during weather tool invocation:", e)

asyncio.run(main())
