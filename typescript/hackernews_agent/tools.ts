import axios from 'axios';

const BASE_URL = "https://hacker-news.firebaseio.com/v0/";

async function getData(endpoint: string): Promise<any> {
    try {
        const response = await axios.get(`${BASE_URL}${endpoint}.json`, { timeout: 10000 });
        return response.data;
    } catch (error: any) {
        console.error(`Error fetching ${endpoint}:`, error.message);
        return null;
    }
}

export async function get_top_story_ids(limit: number = 10): Promise<number[]> {
    const ids = await getData("topstories");
    return ids ? ids.slice(0, limit) : [];
}

export async function get_story(story_id: number): Promise<any> {
    return await getData(`item/${story_id}`);
}
