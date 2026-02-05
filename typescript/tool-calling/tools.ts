import axios from 'axios';
import dotenv from 'dotenv';

dotenv.config();

const OPENWEATHER_API_KEY = process.env.OPENWEATHER_API_KEY;

export function get_time(): string {
  const now = new Date();
  // Format to HH:MM:SS
  return now.toTimeString().split(' ')[0];
}

export async function get_weather(city: string): Promise<any> {
  if (!OPENWEATHER_API_KEY) {
    return { error: "OPENWEATHER_API_KEY not found in environment variables" };
  }

  const baseUrl = "http://api.openweathermap.org/data/2.5/weather";

  try {
    const response = await axios.get(baseUrl, {
      params: {
        q: city,
        appid: OPENWEATHER_API_KEY,
        units: "metric"
      }
    });

    const data = response.data;

    return {
      city: data.name,
      temperature: data.main.temp,
      feels_like: data.main.feels_like,
      description: data.weather[0].description,
      humidity: data.main.humidity,
      wind_speed: data.wind.speed
    };
  } catch (error: any) {
    return { error: `Failed to fetch weather data: ${error.message}` };
  }
}
