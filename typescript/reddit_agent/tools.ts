import axios from 'axios';
import dotenv from 'dotenv';

dotenv.config();

const CLIENT_ID = process.env.REDDIT_CLIENT_ID;
const CLIENT_SECRET = process.env.REDDIT_CLIENT_SECRET;
const USER_AGENT = process.env.REDDIT_USER_AGENT || 'TS-Agent/1.0';

let accessToken: string | null = null;

async function getAccessToken() {
    if (accessToken) return accessToken;
    if (!CLIENT_ID || !CLIENT_SECRET) return null;

    try {
        const auth = Buffer.from(`${CLIENT_ID}:${CLIENT_SECRET}`).toString('base64');
        const response = await axios.post('https://www.reddit.com/api/v1/access_token',
            'grant_type=client_credentials',
            {
                headers: {
                    'Authorization': `Basic ${auth}`,
                    'Content-Type': 'application/x-www-form-urlencoded',
                    'User-Agent': USER_AGENT
                }
            }
        );
        accessToken = response.data.access_token;
        return accessToken;
    } catch (e: any) {
        console.error("Failed to get Reddit access token", e.message);
        return null;
    }
}

export async function search_subreddits(query: string): Promise<any> {
    try {
        const token = await getAccessToken();
        const headers: any = { 'User-Agent': USER_AGENT };
        let url = `https://www.reddit.com/subreddits/search.json`;

        if (token) {
            headers['Authorization'] = `Bearer ${token}`;
            url = `https://oauth.reddit.com/subreddits/search`;
        }

        const response = await axios.get(url, {
            params: { q: query, limit: 5 },
            headers: headers
        });

        // Extract relevant info
        return response.data.data.children.map((child: any) => ({
            name: child.data.display_name,
            title: child.data.title,
            subscribers: child.data.subscribers,
            description: child.data.public_description,
            url: `https://www.reddit.com${child.data.url}`
        }));
    } catch (error: any) {
        return { error: `Failed to search subreddits: ${error.message}` };
    }
}

export async function get_top_posts(subreddit: string, limit: number = 5): Promise<any> {
    try {
        const token = await getAccessToken();
        const headers: any = { 'User-Agent': USER_AGENT };
        const cleanSubreddit = subreddit.replace(/^r\//, '');
        let url = `https://www.reddit.com/r/${cleanSubreddit}/top.json`;

        if (token) {
             headers['Authorization'] = `Bearer ${token}`;
             url = `https://oauth.reddit.com/r/${cleanSubreddit}/top`;
        }

        const response = await axios.get(url, {
            params: { t: 'week', limit: limit },
            headers: headers
        });

        return response.data.data.children.map((child: any) => ({
            title: child.data.title,
            author: child.data.author,
            score: child.data.score,
            url: child.data.url,
            selftext: child.data.selftext ? child.data.selftext.substring(0, 200) + "..." : ""
        }));
    } catch (error: any) {
        return { error: `Failed to get posts from r/${subreddit}: ${error.message}` };
    }
}
