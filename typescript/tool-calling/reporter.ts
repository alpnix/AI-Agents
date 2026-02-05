import dotenv from 'dotenv';
import OpenAI from 'openai';
import { get_time, get_weather } from './tools';

dotenv.config();

const OPENAI_API_KEY = process.env.OPENAI_KEY;

if (!OPENAI_API_KEY) {
  console.log(JSON.stringify({ error: "OPENAI_KEY not found in environment variables" }));
  process.exit(1);
}

const client = new OpenAI({ apiKey: OPENAI_API_KEY });

async function toolful_answer(prompt: string, model: string = "gpt-4o-mini"): Promise<string | null> {
  const messages: OpenAI.Chat.Completions.ChatCompletionMessageParam[] = [
    { role: "system", content: "You are a helpful assistant that can answer questions and help with tasks." },
    { role: "user", content: prompt }
  ];

  let response = await client.chat.completions.create({
    model: model,
    messages: messages,
    tools: [
      {
        type: "function",
        function: {
          name: "get_time",
          description: "Access the current time",
        }
      },
      {
        type: "function",
        function: {
          name: "get_weather",
          description: "Access the weather for any given city",
          parameters: {
            type: "object",
            properties: {
              city: {
                type: "string",
                description: "The city to get the weather for"
              }
            },
            required: ["city"]
          }
        }
      }
    ]
  });

  const tool_calls = response.choices[0].message.tool_calls;
  let answer = response.choices[0].message.content;

  if (tool_calls) {
    messages.push(response.choices[0].message);

    for (const tool_call of tool_calls) {
      const tool_name = tool_call.function.name;
      const tool_args = JSON.parse(tool_call.function.arguments);

      let tool_result;
      if (tool_name === "get_weather") {
        tool_result = await get_weather(tool_args.city);
        messages.push({
          role: "tool",
          tool_call_id: tool_call.id,
          content: JSON.stringify(tool_result)
        });
      } else if (tool_name === "get_time") {
        tool_result = get_time();
        messages.push({
          role: "tool",
          tool_call_id: tool_call.id,
          content: JSON.stringify(tool_result)
        });
      }
    }

    response = await client.chat.completions.create({
      model: model,
      messages: messages
    });
    answer = response.choices[0].message.content;
  }

  return answer;
}

async function toolless_answer(prompt: string, model: string = "gpt-4o-mini"): Promise<AsyncIterable<OpenAI.Chat.Completions.ChatCompletionChunk>> {
  const messages: OpenAI.Chat.Completions.ChatCompletionMessageParam[] = [
    { role: "system", content: "You are a helpful assistant that can answer questions and help with tasks." },
    { role: "user", content: prompt }
  ];

  const stream = await client.chat.completions.create({
    model: model,
    messages: messages,
    stream: true
  });

  return stream;
}

async function main() {
    let prompt = "Hello! How is the weather today in Berlin? Also, what day is it going to be in 5 days?";
    console.log(`Prompt: ${prompt}`);

    let startTime = Date.now();
    let response = await toolful_answer(prompt);
    let toolfulTime = (Date.now() - startTime) / 1000;
    console.log(`Toolful Response: ${response}`);
    console.log(`Toolful Time: ${toolfulTime.toFixed(2)} seconds`);

    console.log("\n" + "=".repeat(50) + "\n");

    prompt = "Hello! How is the weather today in Tokyo?";
    console.log(`Prompt: ${prompt}`);

    startTime = Date.now();
    const stream = await toolless_answer(prompt);

    console.log("Toolless Response:");
    for await (const chunk of stream) {
        process.stdout.write(chunk.choices[0].delta.content || "");
    }
    let toollessTime = (Date.now() - startTime) / 1000;
    console.log(`\nToolless Time: ${toollessTime.toFixed(2)} seconds`);
}

if (require.main === module) {
    main();
}
