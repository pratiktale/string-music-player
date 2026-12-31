"""Export a camera-ready offline HTML file without a CDN or a web server."""
import base64
import gzip
from pathlib import Path

root = Path(__file__).resolve().parent
src = (root / "index.html").read_text(encoding="utf8")
a, b = src.index("// TRACKER_START"), src.index("// TRACKER_END")
embed = """
 const url=async(name,type)=>{
   const decoded=atob(document.getElementById(name).textContent.trim())
   const buffer=new Uint8Array(decoded.length);
   for(let i=0;i<buffer.length;i++)buffer[i]=decoded.charCodeAt(i);
   const stream=new Blob([buffer]).stream().pipeThrough(new DecompressionStream("gzip"));
   return URL.createObjectURL(new Blob([await new Response(stream).arrayBuffer()],{type}))
 };
 const {FilesetResolver,HandLandmarker}=await import(await url('vision','text/javascript'));
 const suffix=await FilesetResolver.isSimdSupported()?'':'_nosimd';
 const files={wasmLoaderPath:await url('js'+suffix,'text/javascript'),
             wasmBinaryPath:await url('wasm'+suffix,'application/wasm')};
 const baseOptions={modelAssetPath:await url('model','application/octet-stream')};
 """
assets = {"vision":"package/vision_bundle.mjs", "model":"hand.task"}
for suffix in ("", "_nosimd"):
    for ext in ("wasm", "js"):
        assets[ext+suffix] = f"package/wasm/vision_wasm{suffix}_internal.{ext}"
extra = []
for key,path in assets.items():
    blob = base64.b64encode(gzip.compress((root/path).read_bytes(), compresslevel=6, mtime=0)).decode()
    extra.append(f'<script type="application/octet-stream" id="{key}">{blob}</script>')
page = (src[:a]+embed+src[b:]).replace("</body>", "\n".join(extra)+"\n</body>")
(root.parent / "Pluck.html").write_text(page,encoding="utf8")
