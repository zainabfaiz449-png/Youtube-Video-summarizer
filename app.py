import os
import re
from urllib.parse import parse_qs, urlparse

import streamlit as st
from groq import Groq
from youtube_transcript_api import YouTubeTranscriptApi

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

st.set_page_config(
    page_title="YouTube Video Summarizer & Q&A",
    page_icon="🎬",
    layout="centered",
)

MODEL_NAME = "openai/gpt-oss-20b"
MAX_TRANSCRIPT_CHARS = 35000


def get_api_key() -> str:
    key = os.getenv("GROQ_API_KEY", "")
    if not key:
        try:
            key = st.secrets.get("GROQ_API_KEY", "")
        except Exception:
            key = ""
    return key


def extract_video_id(url: str) -> str | None:
    url = url.strip()
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", url):
        return url

    parsed = urlparse(url)
    host = parsed.netloc.lower()

    if "youtu.be" in host:
        vid = parsed.path.lstrip("/").split("/")[0]
        return vid if re.fullmatch(r"[A-Za-z0-9_-]{11}", vid) else None

    if "youtube.com" in host:
        if parsed.path == "/watch":
            vid = parse_qs(parsed.query).get("v", [None])[0]
            return vid if vid and re.fullmatch(r"[A-Za-z0-9_-]{11}", vid) else None
        for prefix in ("/shorts/", "/embed/", "/live/"):
            if parsed.path.startswith(prefix):
                vid = parsed.path[len(prefix) :].split("/")[0]
                return vid if re.fullmatch(r"[A-Za-z0-9_-]{11}", vid) else None

    return None


def fetch_transcript_text(video_id: str) -> str:
    ytt_api = YouTubeTranscriptApi()
    fetched = ytt_api.fetch(video_id, languages=["en", "hi", "ur"])
    snippets = [snippet.text.strip() for snippet in fetched if snippet.text.strip()]
    transcript = " ".join(snippets)
    if not transcript:
        raise ValueError("Transcript was empty for this video.")
    return transcript[:MAX_TRANSCRIPT_CHARS]


def summarize_transcript(client: Groq, transcript: str, style: str) -> str:
    system_prompt = (
        "You are a helpful YouTube video summarizer. Provide a clear, accurate "
        "summary based strictly on the provided video transcript. Do not invent facts "
        "not present in the transcript."
    )
    user_prompt = (
        f"Summarize the following YouTube video transcript in a '{style}' format. "
        "Include an overview and key takeaways/bullet points.\n\n"
        f"Transcript:\n{transcript}"
    )
    response = client.chat.completions.create(
        model=MODEL_NAME,
        temperature=0.4,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    return response.choices[0].message.content or ""


def answer_question(client: Groq, transcript: str, summary: str, question: str) -> str:
    system_prompt = (
        "You are a helpful assistant answering questions about a YouTube video. "
        "Answer using the provided transcript and summary. If the answer is not in "
        "the transcript, clearly say that the video does not mention it."
    )
    user_prompt = (
        f"Summary:\n{summary}\n\n"
        f"Transcript:\n{transcript}\n\n"
        f"User Question: {question}"
    )
    response = client.chat.completions.create(
        model=MODEL_NAME,
        temperature=0.3,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    return response.choices[0].message.content or ""


def main() -> None:
    st.title("🎬 YouTube Video Summarizer")
    st.caption(f"Summarize any captioned YouTube video & ask follow-up questions using `{MODEL_NAME}`")

    env_key = get_api_key()
    with st.sidebar:
        st.header("Settings")
        api_key = st.text_input(
            "Groq API Key",
            value=env_key,
            type="password",
            help="Enter your Groq API key or set GROQ_API_KEY in Streamlit Secrets / .env.",
        )
        style = st.selectbox(
            "Summary Style",
            ["Concise Bullet Points", "Detailed Breakdown", "TL;DR + Key Takeaways"],
            index=0,
        )
        st.info(f"Model: `{MODEL_NAME}`")

    if "video_id" not in st.session_state:
        st.session_state.video_id = None
    if "transcript" not in st.session_state:
        st.session_state.transcript = ""
    if "summary" not in st.session_state:
        st.session_state.summary = ""
    if "qa_history" not in st.session_state:
        st.session_state.qa_history = []

    video_url = st.text_input(
        "YouTube Video URL or Video ID",
        placeholder="https://www.youtube.com/watch?v=...",
    )

    if st.button("Summarize Video", type="primary"):
        if not api_key.strip():
            st.error("Please enter your Groq API key in the sidebar or Streamlit Secrets.")
            return

        video_id = extract_video_id(video_url)
        if not video_id:
            st.error("Please enter a valid YouTube URL or 11-character video ID.")
            return

        with st.spinner("Fetching transcript and generating summary..."):
            try:
                transcript = fetch_transcript_text(video_id)
                client = Groq(api_key=api_key.strip())
                summary = summarize_transcript(client, transcript, style)

                st.session_state.video_id = video_id
                st.session_state.transcript = transcript
                st.session_state.summary = summary
                st.session_state.qa_history = []
            except Exception as exc:
                st.error(f"Could not summarize video: {exc}")

    if st.session_state.summary:
        st.divider()
        st.subheader("Summary")
        st.markdown(st.session_state.summary)

        with st.expander("View Transcript Excerpt"):
            st.text(st.session_state.transcript[:4000])

        st.divider()
        st.subheader("Do you have any question?")
        st.caption("Ask anything about what was discussed in this video.")

        with st.form("qa_form", clear_on_submit=True):
            question = st.text_input(
                "Your question",
                placeholder="e.g., What are the main steps mentioned in the video?",
            )
            ask_clicked = st.form_submit_button("Ask Question")

        if ask_clicked:
            if not question.strip():
                st.warning("Please type a question first.")
            elif not api_key.strip():
                st.error("Please enter your Groq API key.")
            else:
                with st.spinner("Finding answer from the video..."):
                    try:
                        client = Groq(api_key=api_key.strip())
                        answer = answer_question(
                            client=client,
                            transcript=st.session_state.transcript,
                            summary=st.session_state.summary,
                            question=question.strip(),
                        )
                        st.session_state.qa_history.append(
                            {"question": question.strip(), "answer": answer}
                        )
                    except Exception as exc:
                        st.error(f"Failed to answer question: {exc}")

        for qa in st.session_state.qa_history:
            st.markdown(f"**Q:** {qa['question']}")
            st.markdown(f"**A:** {qa['answer']}")
            st.markdown("---")


if __name__ == "__main__":
    main()
