import fs from 'fs';
import path from 'path';
import ollama from 'ollama';
import readlineSync from 'readline-sync';

const memoryFile = path.join(__dirname, "memory.txt");
const model = "llama3.2"; // make sure ollama is running and llama3.2 is available

// Ensure memory file exists
if (!fs.existsSync(memoryFile)) {
    fs.writeFileSync(memoryFile, "");
}

function getUserInput(): string {
    return readlineSync.question("You: ").trim();
}

function loadMemory(): string {
    try {
        const content = fs.readFileSync(memoryFile, 'utf-8');
        return content.trim().replace(/\n/g, ",");
    } catch (e) {
        return "";
    }
}

function saveToMemory(memoryObject: string) {
    let parsedList: string[] = [];
    try {
        const cleaned = memoryObject.trim();
        if (cleaned.startsWith('[') && cleaned.endsWith(']')) {
            let jsonString = cleaned;
             if (jsonString.includes("'")) {
                 const matches = cleaned.matchAll(/'([^']*)'| "([^"]*)"/g);
                 for (const match of matches) {
                     parsedList.push(match[1] || match[2]);
                 }
             } else {
                 parsedList = JSON.parse(jsonString);
             }
        } else {
             console.log("Could not parse memory object as list:", memoryObject);
             return;
        }

        const currentContent = fs.readFileSync(memoryFile, 'utf-8');
        const lines = currentContent.split('\n');

        for (const item of parsedList) {
             if (!lines.includes(item)) {
                 fs.appendFileSync(memoryFile, item + "\n");
             }
        }

    } catch (e: any) {
        console.error(`Error saving to memory: ${e.message}`);
    }
}

async function main() {
    const messages = [
        {
            role: "system",
            content: `You are a helpful assistant that can answer questions and help with tasks. Always keep short and brief answers. Take a look at memory from previous conversations if needed. Memory: ${loadMemory()}. Don't treat these pieces of memory as literals in your conversation, they are just information you have about the user.`
        }
    ];

    const memoryQueue = [
        {
            role: "system",
            content: "You are a helpful assistant to store the key details of the conversation in a memory. In each turn, you will be given a conversation history and you are expected to extract key details from the conversation history to be used later either in the form of a graph representation or key words that you can pick up or whichever method you think is the most relevant for agent memory just output that format. Don't lose the key information from the conversation history and keep it brief. Return your answer in a list. The format example could be something like ```['likes apples', 'has never rock climbed', ...]```. Only include elements items in the list if the item teaches us something about the user, don't include generic information that will not be useful later no. Essentially, the whole idea is to keep some previous memory of the user based on the conversation they had. Don't include any additional note or information apart from this list as I want it to be easily parsible. Just provide the list and that's fine."
        }
    ];

    while (true) {
        try {
            const prompt = getUserInput();
            if (prompt.toLowerCase() === 'exit') break;

            messages.push({ role: "user", content: prompt });

            const response = await ollama.chat({ model: model, messages: messages });
            const modelAnswer = response.message.content.replace(/\n\n/g, "\n");

            messages.push({ role: "assistant", content: modelAnswer });
            console.log(`Model: ${modelAnswer}\n`);

            try {
                memoryQueue.push({ role: "user", content: JSON.stringify(messages) });
                const memRes = await ollama.chat({ model: model, messages: memoryQueue });
                const memoryObject = memRes.message.content;
                saveToMemory(memoryObject);
            } catch (e: any) {
                 console.error(`Memory couldn't be saved: ${e.message}`);
            }

        } catch (e: any) {
            console.error(`Model couldn't answer: ${e.message}`);
        }
    }
}

if (require.main === module) {
    main();
}
