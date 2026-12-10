import base64, io
import numpy as np
import streamlit as st
from PIL import Image

st.set_page_config(layout="wide")
img = Image.fromarray((np.random.default_rng(1).integers(0,255,(40,60,3))).astype(np.uint8))
buf = io.BytesIO(); img.save(buf, "PNG")
b64 = base64.b64encode(buf.getvalue()).decode()
st.html(f"""
<style>
.zoomwrap {{display:block; position:relative;}}
.zoomwrap input {{position:absolute; inset:0; opacity:0; width:100%; height:100%; cursor:zoom-in; margin:0; z-index:3;}}
.zoomwrap input:checked {{position:fixed; inset:0; width:100vw; height:100vh; z-index:900; background:rgba(16,38,46,.85);}}
.zoomwrap img {{width:100%; display:block; border:1px solid #ccc;}}
.zoomwrap input:checked ~ img {{position:fixed; inset:0; margin:auto; max-width:92vw; max-height:92vh; width:auto; z-index:901; pointer-events:none; background:#fff; padding:10px;}}
.venn {{position:relative; width:340px; height:300px; margin: 0 auto;}}
.venn .circle {{position:absolute; width:190px; height:190px; border-radius:50%; border:2px solid; box-sizing:border-box;}}
.venn .v {{position:absolute; font:600 18px ui-monospace, monospace; transform:translate(-50%,-50%);}}
</style>
<label class="zoomwrap" id="zw"><input type="checkbox" id="zc"><img id="zi" src="data:image/png;base64,{b64}"></label>
<div class="venn">
  <div class="circle" style="left:10px; top:20px; border-color:#c0392b;"></div>
  <div class="circle" style="left:140px; top:20px; border-color:#27ae60;"></div>
  <div class="circle" style="left:75px; top:110px; border-color:#2c3e9a;"></div>
  <span class="v" style="left:105px; top:70px;">0</span>
  <span class="v" style="left:235px; top:70px;">1</span>
  <span class="v" style="left:170px; top:105px;">0</span>
  <span class="v" style="left:60px; top:230px;">1</span>
</div>
""")
