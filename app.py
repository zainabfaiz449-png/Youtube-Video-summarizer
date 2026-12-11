from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api.proxies import GenericProxyConfig


def build_transcript_client() -> YouTubeTranscriptApi:
    proxy_url = os.getenv("PROXY_URL", "")
    if not proxy_url:
        try:
            proxy_url = st.secrets.get("PROXY_URL", "")
        except Exception:
            proxy_url = ""

    if proxy_url.strip():
        proxy_cfg = GenericProxyConfig(
            http_url=proxy_url.strip(),
            https_url=proxy_url.strip(),
        )
        return YouTubeTranscriptApi(proxy_config=proxy_cfg)

    return YouTubeTranscriptApi()


def fetch_transcript_text(video_id: str) -> str:
    ytt_api = build_transcript_client()
    fetched = ytt_api.fetch(video_id, languages=["en", "hi", "ur"])
    snippets = [snippet.text.strip() for snippet in fetched if snippet.text.strip()]
    transcript = " ".join(snippets)
    if not transcript:
        raise ValueError("Transcript was empty for this video.")
    return transcript[:MAX_TRANSCRIPT_CHARS]
