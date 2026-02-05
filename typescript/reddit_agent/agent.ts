import express from 'express';
import dotenv from 'dotenv';
import OpenAI from 'openai';
import { search_subreddits, get_top_posts } from './tools';

dotenv.config();

const app = express();
const port = 3000;

const OPENAI_API_KEY = process.env.OPENAI_KEY || process.env.OPENAI_API_KEY;

if (!OPENAI_API_KEY) {
    console.warn("OPENAI_KEY or OPENAI_API_KEY not found in environment variables. Requests will fail.");
}

const client = new OpenAI({ apiKey: OPENAI_API_KEY || "dummy" });

const tools: OpenAI.Chat.Completions.ChatCompletionTool[] = [
    {
        type: "function",
        function: {
            name: "search_subreddits",
            description: "Search for subreddits that match a query",
            parameters: {
                type: "object",
                properties: {
                    query: { type: "string", description: "The search query" }
                },
                required: ["query"]
            }
        }
    },
    {
        type: "function",
        function: {
            name: "get_top_posts",
            description: "Get top posts from a specific subreddit",
            parameters: {
                type: "object",
                properties: {
                    subreddit: { type: "string", description: "The name of the subreddit" },
                    limit: { type: "number", description: "Number of posts to return (default 5)" }
                },
                required: ["subreddit"]
            }
        }
    }
];

async function runAgent(query: string): Promise<string> {
    const messages: OpenAI.Chat.Completions.ChatCompletionMessageParam[] = [
        {
            role: "system",
            content: "You are a prolific Reddit researcher and assistant. You can find subreddits, read posts, and summarize discussions. Use natural language to search for subreddits that match the user's query. When searching, look for subreddits that are active and relevant. Provide summaries of top posts if requested. Always be helpful and concise."
        },
        { role: "user", content: query }
    ];

    let response = await client.chat.completions.create({
        model: "gpt-4o",
        messages: messages,
        tools: tools,
        tool_choice: "auto"
    });

    let message = response.choices[0].message;
    let toolCalls = message.tool_calls;

    // Basic loop for tool calls (handling up to 5 turns to prevent infinite loops)
    let turns = 0;
    while (toolCalls && turns < 5) {
        messages.push(message);

        for (const toolCall of toolCalls) {
            const toolName = toolCall.function.name;
            const toolArgs = JSON.parse(toolCall.function.arguments);
            let toolResult;

            console.log(`Calling tool: ${toolName} with args:`, toolArgs);

            if (toolName === "search_subreddits") {
                toolResult = await search_subreddits(toolArgs.query);
            } else if (toolName === "get_top_posts") {
                toolResult = await get_top_posts(toolArgs.subreddit, toolArgs.limit);
            }

            messages.push({
                role: "tool",
                tool_call_id: toolCall.id,
                content: JSON.stringify(toolResult)
            });
        }

        response = await client.chat.completions.create({
            model: "gpt-4o",
            messages: messages,
            tools: tools,
            tool_choice: "auto"
        });

        message = response.choices[0].message;
        toolCalls = message.tool_calls;
        turns++;
    }

    return message.content || "No response generated.";
}

app.get('/search', async (req, res) => {
    const query = req.query.query as string;
    if (!query) {
        res.status(400).json({ error: "Query parameter is required" });
        return;
    }

    try {
        const response = await runAgent(query);
        res.json({ response });
    } catch (error: any) {
        console.error("Error in agent run:", error);
        res.status(500).json({ error: "Internal server error: " + error.message });
    }
});

if (require.main === module) {
    app.listen(port, () => {
        console.log(`Reddit agent server listening at http://localhost:${port}`);
    });
}

export { app };
