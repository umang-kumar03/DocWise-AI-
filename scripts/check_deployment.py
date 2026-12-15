"""Read the initial Streamlit view only. Never submit a document or a chat turn."""
import sys
import time
from urllib.parse import urlsplit

import requests
from streamlit.proto.BackMsg_pb2 import BackMsg
from streamlit.proto.ForwardMsg_pb2 import ForwardMsg
from websockets.sync.client import connect

PUBLIC = "https://fiaezu2sbz3cud8jjk83ax.streamlit.app"
MARKER = "Grounding revision 8"


def check(base):
    host = urlsplit(base)
    with requests.Session() as client:
        page = client.get(base, timeout=20)
        if urlsplit(page.url).hostname != host.hostname:
            raise RuntimeError("redirected away from public app")
        health = client.get(base + "/_stcore/health", timeout=15)
        if health.status_code != 200 or health.text.strip() != "ok":
            raise RuntimeError("health check failed")
        cookie = client.prepare_request(requests.Request("GET", base)).headers.get("Cookie", "")
        scheme = "wss" if host.scheme == "https" else "ws"
        with connect(f"{scheme}://{host.netloc}/_stcore/stream", origin=base, subprotocols=["streamlit"],
                     additional_headers={"Cookie": cookie}, open_timeout=15, close_timeout=3) as ws:
            start = BackMsg()
            start.rerun_script.SetInParent()
            ws.send(start.SerializeToString())
            found = False
            for _ in range(400):
                msg = ForwardMsg.FromString(ws.recv(timeout=30))
                if msg.HasField("script_finished"):
                    return found and msg.script_finished == ForwardMsg.FINISHED_SUCCESSFULLY
                if msg.HasField("delta"):
                    element = msg.delta.new_element
                    if element.HasField("exception"):
                        return False
                    found |= MARKER in element.markdown.body
    return False


if __name__ == "__main__":
    local = "--local" in sys.argv
    for attempt in range(1 if local else 3):
        if attempt:
            time.sleep(25)
        try:
            if check("http://127.0.0.1:8513" if local else PUBLIC):
                print("::notice::App healthy and grounding revision 8 rendered successfully")
                sys.exit(0)
            print("::warning::App did not render the expected revision")
        except Exception as exc:
            print(f"::warning::App check unavailable ({type(exc).__name__})")
    sys.exit(1)
