"""Interactive demo (proposal: Gradio).

    python app.py --checkpoint artifacts/demo/checkpoint.pt

If Gradio is not installed, a dependency-free local web page is served
instead, so the demo always runs:  pip install gradio  for the nicer UI.
"""
from __future__ import annotations

import argparse
import html
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs

from .generate import complete_text, load_model


def run_gradio(model, tokenizer, device, share: bool = False) -> None:
    import gradio as gr

    def predict(prompt, max_new_tokens, temperature, top_k):
        return complete_text(model, tokenizer, device, prompt or "বাংলা ভাষা",
                             int(max_new_tokens), float(temperature), int(top_k))

    demo = gr.Interface(
        fn=predict,
        inputs=[gr.Textbox(label="প্রম্পট (Prompt)", value="বাংলা ভাষা"),
                gr.Slider(10, 300, value=80, step=10, label="Max new tokens"),
                gr.Slider(0.0, 1.5, value=0.8, step=0.05, label="Temperature"),
                gr.Slider(1, 100, value=40, step=1, label="Top-k")],
        outputs=gr.Textbox(label="বর্ণবুনন-এর লেখা", lines=8),
        title="বর্ণবুনন · BornoBoonon",
        description="নিজের হাতে বানানো ছোট্ট বাংলা Language Model — BPE tokenizer, "
                    "Transformer, AdamW, সবই scratch থেকে।",
        examples=[["বাংলা ভাষা", 80, 0.8, 40], ["খুলনা শহরে", 80, 0.8, 40],
                  ["বিজ্ঞান আমাদের", 80, 0.7, 40]],
    )
    demo.launch(share=share)


def run_builtin(model, tokenizer, device, port: int = 7860) -> None:
    page = """<!doctype html><html lang="bn"><meta charset="utf-8">
<title>বর্ণবুনন · BornoBoonon</title>
<body style="font-family:sans-serif;max-width:720px;margin:40px auto;padding:0 16px">
<h1>বর্ণবুনন · BornoBoonon</h1>
<p>নিজের হাতে বানানো ছোট্ট বাংলা Language Model। প্রম্পট লিখে বোতাম চাপুন।</p>
<form method="post">
<textarea name="prompt" rows="3" style="width:100%">{prompt}</textarea><br>
<label>Tokens <input name="tokens" type="number" value="80" min="10" max="300"></label>
<label>Temperature <input name="temp" type="number" value="0.8" step="0.05" min="0" max="1.5"></label>
<button type="submit">লেখা তৈরি করুন</button></form>
<pre style="white-space:pre-wrap;background:#f4f4f4;padding:16px">{output}</pre>
</body></html>"""

    class Handler(BaseHTTPRequestHandler):
        def _send(self, prompt: str, output: str):
            body = page.format(prompt=html.escape(prompt),
                               output=html.escape(output)).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send("বাংলা ভাষা", "")

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            form = parse_qs(self.rfile.read(length).decode("utf-8"))
            prompt = form.get("prompt", ["বাংলা ভাষা"])[0]
            tokens = int(form.get("tokens", ["80"])[0])
            temp = float(form.get("temp", ["0.8"])[0])
            self._send(prompt, complete_text(model, tokenizer, device, prompt,
                                             tokens, temp))

        def log_message(self, *args):  # keep the console quiet
            pass

    print(f"BornoBoonon demo: http://127.0.0.1:{port}  (Ctrl+C to stop)")
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()


def main() -> None:
    ap = argparse.ArgumentParser(description="BornoBoonon demo")
    ap.add_argument("--checkpoint", default="artifacts/demo/checkpoint.pt")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="Gradio public link")
    args = ap.parse_args()
    model, tokenizer, device = load_model(args.checkpoint, args.tokenizer)
    try:
        import gradio  # noqa: F401
    except ImportError:
        run_builtin(model, tokenizer, device, args.port)
    else:
        run_gradio(model, tokenizer, device, args.share)


if __name__ == "__main__":
    main()
