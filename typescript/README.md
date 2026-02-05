# TypeScript AI Agents

This directory contains TypeScript equivalents of the Python AI agents found in the root of this repository.

## Setup

1.  Navigate to the `typescript` directory:
    ```bash
    cd typescript
    ```

2.  Install dependencies:
    ```bash
    npm install
    ```

3.  Configure Environment Variables:
    Create a `.env` file in the root (or `typescript/`) with the following keys (depending on which agent you run):

    ```env
    OPENAI_KEY=your_openai_api_key
    OPENWEATHER_API_KEY=your_openweather_api_key
    REDDIT_CLIENT_ID=your_reddit_client_id
    REDDIT_CLIENT_SECRET=your_reddit_client_secret
    REDDIT_USER_AGENT=your_reddit_user_agent
    ```

## Agents

### Tool Calling Agent
Equivalent to `../tool-calling/`. demonstrates manual tool calling with OpenAI.

-   **Run:**
    ```bash
    npx ts-node tool-calling/reporter.ts
    ```

### User Memory Agent
Equivalent to `../user-memory/`. Uses `ollama` (local LLM) and maintains a persistent memory file.
*Prerequisite:* Ensure [Ollama](https://ollama.com/) is running and `llama3.2` model is pulled (`ollama pull llama3.2`).

-   **Run:**
    ```bash
    npx ts-node user-memory/conversation.ts
    ```

### Reddit Agent
Equivalent to `../reddit_agent.py`. An Express server providing a search endpoint that uses an agent to query Reddit.

-   **Run Server:**
    ```bash
    npx ts-node reddit_agent/agent.ts
    ```
-   **Test Endpoint:**
    Open `http://localhost:3000/search?query=cool+python+projects` in your browser or use curl.

### Hacker News Agent
Equivalent to `../hackernews_agent.ipynb`. Fetches top stories from Hacker News and summarizes them.

-   **Run:**
    ```bash
    npx ts-node hackernews_agent/agent.ts
    ```
