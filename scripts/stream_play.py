#!/usr/bin/env python3
"""
Stream TTS audio from kitten-tts-server and play through speakers in real-time.

Requirements:
    pip install requests pyaudio

Usage:
    python stream_play.py "Hello, this is a streaming TTS test!"
    python stream_play.py --voice Bella --speed 1.2 "Some text to speak"
    python stream_play.py --host localhost --port 8080 "Hello world"
"""

import argparse
import base64
import json
import struct
import sys

import pyaudio
import requests


SAMPLE_RATE = 24000
CHANNELS = 1
SAMPLE_WIDTH = 2  # 16-bit PCM


def stream_and_play(host: str, port: int, text: str, voice: str, speed: float):
    url = f"http://{host}:{port}/v1/audio/speech"
    payload = {
        "input": text,
        "voice": voice,
        "speed": speed,
        "response_format": "pcm",
        "stream": True,
    }

    pa = pyaudio.PyAudio()
    stream = pa.open(
        format=pyaudio.paInt16,
        channels=CHANNELS,
        rate=SAMPLE_RATE,
        output=True,
    )

    print(f"Streaming: \"{text}\"  (voice={voice}, speed={speed})")

    try:
        resp = requests.post(url, json=payload, stream=True, timeout=30)
        resp.raise_for_status()

        for line in resp.iter_lines(decode_unicode=True):
            if not line:
                continue
            # SSE lines are prefixed with "data: "
            if line.startswith("data: "):
                line = line[len("data: "):]

            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue

            event_type = event.get("type")

            if event_type == "speech.audio.delta":
                pcm_bytes = base64.b64decode(event["delta"])
                stream.write(pcm_bytes)

            elif event_type == "speech.audio.done":
                print("Done.")
                break

            elif event_type == "error":
                print(f"Server error: {event['error']['message']}", file=sys.stderr)
                sys.exit(1)

    except requests.exceptions.ConnectionError:
        print(f"Could not connect to {url}. Is the server running?", file=sys.stderr)
        sys.exit(1)
    finally:
        stream.stop_stream()
        stream.close()
        pa.terminate()


def main():
    parser = argparse.ArgumentParser(description="Stream TTS and play through speakers")
    parser.add_argument("text", help="Text to synthesize")
    parser.add_argument("--host", default="127.0.0.1", help="Server host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Server port (default: 8080)")
    parser.add_argument("--voice", default="Bruno", help="Voice name (default: Bruno)")
    parser.add_argument("--speed", type=float, default=1.0, help="Speed multiplier (default: 1.0)")
    args = parser.parse_args()

    stream_and_play(args.host, args.port, args.text, args.voice, args.speed)


if __name__ == "__main__":
    main()
