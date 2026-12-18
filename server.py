"""Run from the repository root. Model files are downloaded on first use."""
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import json
import os
import urllib.request
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

root = Path(os.getenv("MODEL_DIR", "model"))
root.mkdir(exist_ok=True)
for path in ("tokenizer.json", "onnx/model_quantized.onnx"):
    target = root / Path(path).name
    if not target.exists():
        tmp = target.with_suffix(".part")
        urllib.request.urlretrieve("https://huggingface.co/Xenova/paraphrase-multilingual-MiniLM-L12-v2/resolve/main/" + path, tmp)
        tmp.replace(target)
tok = Tokenizer.from_file(str(root / "tokenizer.json"))
tok.enable_truncation(max_length=128)
tok.enable_padding(pad_id=1, pad_token="<pad>")
config = ort.SessionOptions()
config.intra_op_num_threads = 2
model = ort.InferenceSession(str(root / "model_quantized.onnx"), config, providers=["CPUExecutionProvider"])

def similarities(texts):
    tokens = tok.encode_batch(texts)
    data = {key: np.array([getattr(t, attr) for t in tokens], dtype=np.int64)
            for key, attr in [('input_ids','ids'), ('attention_mask','attention_mask'), ('token_type_ids','type_ids')]}
    hidden = model.run(None, {i.name:data[i.name] for i in model.get_inputs()})[0]
    vectors = (hidden * data["attention_mask"][:,:,None]).sum(axis=1)
    vectors /= np.maximum(np.linalg.norm(vectors,axis=1,keepdims=True),1e-8)
    return (vectors[1:] @ vectors[0]).tolist()

class App(BaseHTTPRequestHandler):
    def reply(self, body, mime):
        self.send_response(200)
        self.send_header('Content-Type', mime+'; charset=utf-8')
        self.send_header('Content-Length',str(len(body)))
        self.send_header('Cache-Control','no-store')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.split('?')[0] in ('/', '/index.html'):
            self.reply(Path('index.html').read_bytes(),'text/html')
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != '/coach' or self.headers.get_content_type() != 'application/json':
            return self.send_error(400)
        try:
            size = int(self.headers.get('Content-Length',0))
            if not 0 < size <= 12000:
                raise ValueError
            data = json.loads(self.rfile.read(size))
            if not isinstance(data,list) or len(data)!=4 or not all(isinstance(v,str) and 0<len(v)<=1500 for v in data):
                raise ValueError
        except (TypeError, ValueError):
            return self.send_error(400)
        self.reply(json.dumps(similarities(data)).encode(),'application/json')

if __name__ == '__main__':
    HTTPServer((os.getenv('HOST','0.0.0.0'),3000),App).serve_forever()
