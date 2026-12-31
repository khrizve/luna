"""Media, weather, joke, and web browsing helpers and tools."""

from __future__ import annotations

import logging
import os
import platform
import subprocess
import webbrowser
from typing import Any, Callable

import pyjokes
import requests

from luna_core.brain.registry import ToolRegistry
from luna_core.context import AppContext
from luna_core.tools.system import check_online_status


def get_joke() -> str:
    return pyjokes.get_joke()


_WMO_WEATHER_CODES: dict[int, str] = {
    0: "clear sky",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "foggy",
    48: "rime fog",
    51: "light drizzle",
    53: "moderate drizzle",
    55: "dense drizzle",
    61: "slight rain",
    63: "moderate rain",
    65: "heavy rain",
    71: "slight snow",
    73: "moderate snow",
    75: "heavy snow",
    80: "light rain showers",
    81: "moderate rain showers",
    82: "violent rain showers",
    95: "thunderstorm",
    96: "thunderstorm with slight hail",
    99: "thunderstorm with heavy hail",
}


def fetch_weather_open_meteo(city: str) -> str:
    """Fetch current weather via Open-Meteo (free, keyless, no account needed)."""
    target = str(city or "").strip()
    if not target or target.lower() == "your city":
        return "Please tell me a city name or set your Home City in Settings."
    try:
        geo = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": target, "count": 1, "language": "en", "format": "json"},
            timeout=10,
        ).json()
        results = geo.get("results") or []
        if not results:
            return f"Sorry, I couldn't find the location '{target}'."
        loc = results[0]
        lat = loc["latitude"]
        lon = loc["longitude"]
        resolved_name = loc.get("name") or target

        wx = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,relative_humidity_2m,apparent_temperature,weather_code,wind_speed_10m",
            },
            timeout=10,
        ).json()
        current = wx.get("current") or {}
        if "temperature_2m" not in current:
            return "Weather information is unavailable right now."
        temp = current["temperature_2m"]
        feels = current.get("apparent_temperature", temp)
        hum = current.get("relative_humidity_2m")
        code = int(current.get("weather_code", -1))
        desc = _WMO_WEATHER_CODES.get(code, "variable conditions")
        report = f"The current temperature in {resolved_name} is {temp}°C (feels like {feels}°C) with {desc}"
        if hum is not None:
            report += f" and {hum}% humidity"
        return report + "."
    except requests.exceptions.RequestException as e:
        logging.error(f"Open-Meteo weather error: {e}")
        return "A network error occurred while fetching the weather."


def _is_real_weather_key(api_key: str) -> bool:
    key = str(api_key or "").strip()
    return bool(key) and key != "YOUR_OPENWEATHER_API_KEY_HERE"


def fetch_weather(city: str, api_key: str = "") -> str:
    """Use OpenWeatherMap when a valid key is configured, else keyless Open-Meteo."""
    if _is_real_weather_key(api_key):
        url = (
            f"https://api.openweathermap.org/data/2.5/weather"
            f"?q={city}&appid={api_key}&units=metric"
        )
        try:
            resp = requests.get(url, timeout=10).json()
            if resp.get("main"):
                temp = resp["main"]["temp"]
                desc = resp["weather"][0]["description"]
                return f"The current temperature in {city} is {temp}°C with {desc}."
            logging.warning(
                f"OpenWeatherMap unavailable ({resp.get('message', 'unknown')}); falling back to Open-Meteo."
            )
        except requests.exceptions.RequestException as e:
            logging.warning(f"OpenWeatherMap request failed ({e}); falling back to Open-Meteo.")
    return fetch_weather_open_meteo(city)


def play_video_auto(
    video_name: str,
    speak_cb: Callable[[str], None] | None = None,
) -> str:
    def _say(msg: str) -> None:
        if speak_cb is not None:
            speak_cb(msg)

    if not video_name:
        msg = "Please specify the video name."
        _say(msg)
        return msg

    if check_online_status():
        try:
            import yt_dlp

            _say(f"Searching for {video_name} online.")
            ydl_opts = {
                "quiet": True,
                "no_warnings": True,
                "extract_flat": True,
                "default_search": "ytsearch1",
                "noplaylist": True,
            }
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(f"ytsearch1:{video_name}", download=False)
                entries = (info or {}).get("entries", [])
                if entries:
                    vid_id = entries[0].get("id")
                    if vid_id:
                        webbrowser.open(f"https://www.youtube.com/watch?v={vid_id}")
                        msg = f"Playing {video_name} on YouTube."
                        _say(msg)
                        return msg
            _say("Could not find the video online. Checking your local library.")
        except Exception as e:
            logging.error(f"Online video error: {e}")
            _say("Online search failed. Checking your local library.")

    try:
        video_dir = os.path.join(os.path.expanduser("~"), "Videos")
        for root, _, files in os.walk(video_dir):
            for f in files:
                if video_name.lower() in f.lower() and f.endswith(
                    (".mp4", ".avi", ".mkv", ".mp3", ".wav", ".flac")
                ):
                    path = os.path.join(root, f)
                    sys_p = platform.system().lower()
                    if sys_p == "windows":
                        os.startfile(path)
                    else:
                        subprocess.run(["xdg-open" if sys_p == "linux" else "open", path])
                    msg = f"Playing {f} from your local library."
                    _say(msg)
                    return msg
        msg = "I couldn't find that video in your local library either."
        _say(msg)
        return msg
    except Exception as e:
        logging.error(f"Offline video error: {e}")
        msg = "An error occurred while searching your local library."
        _say(msg)
        return msg


SITE_URLS: dict[str, str] = {
    "youtube": "https://www.youtube.com",
    "google": "https://www.google.com",
    "github": "https://github.com",
    "gmail": "https://mail.google.com",
    "chatgpt": "https://chatgpt.com",
    "openai": "https://openai.com",
    "reddit": "https://www.reddit.com",
    "wikipedia": "https://www.wikipedia.org",
    "twitter": "https://twitter.com",
    "x": "https://x.com",
    "facebook": "https://www.facebook.com",
    "instagram": "https://www.instagram.com",
    "netflix": "https://www.netflix.com",
    "whatsapp": "https://web.whatsapp.com",
    "spotify": "https://open.spotify.com",
}


def perform_web_browsing(
    command: str,
    speak_cb: Callable[[str], None] | None = None,
) -> str:
    def _say(msg: str) -> None:
        if speak_cb is not None:
            speak_cb(msg)

    cmd = command.lower().strip()
    site: str | None = None
    for prefix in ("open up ", "go to ", "launch ", "open "):
        if cmd.startswith(prefix):
            site = cmd[len(prefix) :].strip().strip(" ?.!")
            break
    if site is not None:
        if site in SITE_URLS:
            label = "YouTube" if site == "youtube" else site.title()
            msg = f"Opening {label}."
            _say(msg)
            webbrowser.open(SITE_URLS[site])
            return msg
        if "youtube" in site:
            msg = "Opening YouTube."
            _say(msg)
            webbrowser.open(SITE_URLS["youtube"])
            return msg
        if "google" in site:
            msg = "Opening Google."
            _say(msg)
            webbrowser.open(SITE_URLS["google"])
            return msg
        if "." in site:
            msg = f"Opening {site}."
            _say(msg)
            webbrowser.open(f"https://{site}")
            return msg
        msg = f"Opening {site}."
        _say(msg)
        webbrowser.open(f"https://www.{site}.com")
        return msg

    if cmd.startswith("search"):
        query = cmd.replace("search", "", 1).replace("for", "", 1).strip()
        if not query:
            msg = "Please tell me what to search for."
            _say(msg)
            return msg
        msg = f"Searching for {query}."
        _say(msg)
        webbrowser.open(f"https://google.com/search?q={query.replace(' ', '+')}")
        return msg

    msg = "Sorry, I didn't understand that browsing command."
    _say(msg)
    return msg


def register(registry: ToolRegistry, ctx: AppContext) -> None:
    @registry.tool(
        name="get_weather",
        description="Get current weather conditions for a city.",
        parameters={
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "City name (defaults to configured home city).",
                },
            },
        },
    )
    def get_weather(city: str = "") -> dict[str, str]:
        target = city.strip() or ctx.config.home_city
        return {"report": fetch_weather(target, ctx.config.weather_api_key)}

    @registry.tool(
        name="tell_joke",
        description="Get a random programming/lighthearted joke.",
        parameters={"type": "object", "properties": {}},
    )
    def tell_joke() -> dict[str, str]:
        return {"joke": get_joke()}

    @registry.tool(
        name="play_video",
        description="Search and play a video or song on YouTube (or local ~/Videos fallback).",
        parameters={
            "type": "object",
            "properties": {
                "video_name": {"type": "string", "description": "Title or keywords to play."},
            },
            "required": ["video_name"],
        },
    )
    def play_video(video_name: str) -> dict[str, str]:
        return {"result": play_video_auto(video_name, speak_cb=None)}

    @registry.tool(
        name="open_website",
        description="Open a website in the default browser.",
        parameters={
            "type": "object",
            "properties": {
                "site": {"type": "string", "description": "Site name or domain, e.g. github.com."},
            },
            "required": ["site"],
        },
    )
    def open_website(site: str) -> dict[str, Any]:
        return {"result": perform_web_browsing(f"open {site}", speak_cb=None)}

    @registry.tool(
        name="web_search",
        description="Open a Google web search in the default browser.",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query."},
            },
            "required": ["query"],
        },
    )
    def web_search(query: str) -> dict[str, Any]:
        return {"result": perform_web_browsing(f"search {query}", speak_cb=None)}
