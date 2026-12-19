"""Local launcher for the live interactive Drosophila brain browser demo (`demo.html`).

Usage:
    python -m synapses.interactive_demo
"""
from __future__ import annotations

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import webbrowser

ROOT = Path(__file__).resolve().parent.parent


def serve(port=8765, open_browser=True):
    assert (ROOT / "demo.html").exists(), "demo.html missing"
    assert (ROOT / "demo" / "song_7201_demo.json").exists(), "demo/song_7201_demo.json missing"
    handler = partial(SimpleHTTPRequestHandler, directory=str(ROOT))
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    url = f"http://127.0.0.1:{port}/demo.html"
    print(f"Serving Rhythm Swarm Live Drosophila Brain Demo at {url} (Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    serve()
