import dotenv from 'dotenv';
import OpenAI from 'openai';
import { get_top_story_ids, get_story } from './tools';

dotenv.config();

const OPENAI_API_KEY = process.env.OPENAI_KEY || process.env.OPENAI_API_KEY;

if (!OPENAI_API_KEY) {
    console.warn("OPENAI_KEY or OPENAI_API_KEY not found. Requests will fail.");
}

const client = new OpenAI({ apiKey: OPENAI_API_KEY || "dummy" });

const tools: OpenAI.Chat.Completions.ChatCompletionTool[] = [
    {
        type: "function",
        function: {
            name: "get_top_story_ids",
            description: "Get the top story ids from Hacker News",
            parameters: {
                type: "object",
                properties: {
                    limit: { type: "number", description: "Number of stories to fetch (default 10)" }
                }
            }
        }
    },
    {
        type: "function",
        function: {
            name: "get_story",
            description: "Get the data of any given post on Hacker News. Data includes title, url, score, by, and time",
            parameters: {
                type: "object",
                properties: {
                    story_id: { type: "number", description: "The story ID" }
                },
                required: ["story_id"]
            }
        }
    }
];

async function runAgent(prompt: string) {
    const messages: OpenAI.Chat.Completions.ChatCompletionMessageParam[] = [
        { role: "system", content: "You are a helpful assistant that can answer questions about Hacker News." },
        { role: "user", content: prompt }
    ];

    console.log(`User: ${prompt}`);

    let response = await client.chat.completions.create({
        model: "gpt-4o",
        messages: messages,
        tools: tools,
        tool_choice: "auto"
    });

    let message = response.choices[0].message;
    let toolCalls = message.tool_calls;

    let turns = 0;
    while (toolCalls && turns < 10) { // Allow more turns as it might fetch many stories
        messages.push(message);

        for (const toolCall of toolCalls) {
            const toolName = toolCall.function.name;
            const toolArgs = JSON.parse(toolCall.function.arguments);
            let toolResult;

            console.log(`Calling tool: ${toolName} with args:`, toolArgs);

            if (toolName === "get_top_story_ids") {
                toolResult = await get_top_story_ids(toolArgs.limit);
            } else if (toolName === "get_story") {
                toolResult = await get_story(toolArgs.story_id);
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

    console.log(`Assistant: ${message.content}`);
}

async function main() {
    await runAgent("What are the top trends in the recent Hacker News posts? Give me examples and explain what these projects are.");
}

if (require.main === module) {
    main();
}
