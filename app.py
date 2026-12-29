import os
import pickle

import pandas as pd
from flask import Flask, jsonify, render_template_string, request

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE_DIR, "ridge.pkl"), "rb") as f:
    model = pickle.load(f)

# name: (label, unit / hint, step, max, example)
FIELDS = {
    "Pregnancies": ("Pregnancies", "number of times", 1, 20, 2),
    "Glucose": ("Glucose", "mg/dL, 2-hour test", 1, 300, 120),
    "BloodPressure": ("Blood pressure", "diastolic, mm Hg", 1, 200, 70),
    "SkinThickness": ("Skin thickness", "triceps fold, mm", 1, 100, 20),
    "Insulin": ("Insulin", "2-hour serum, \u00b5U/mL", 1, 900, 80),
    "BMI": ("BMI", "kg/m\u00b2", 0.1, 80, 28.5),
    "DiabetesPedigreeFunction": ("Diabetes pedigree", "family history score", 0.001, 3, 0.45),
    "Age": ("Age", "years", 1, 120, 33),
}

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GlucoShape: diabetes model check</title>
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,800&display=swap" rel="stylesheet">
<style>
:root{color-scheme:light;--bg:#f1effb;--card:#fff;--ink:#1d1740;--muted:#625c85;--line:#d9d5ee;--accent:#5b3df5;--yes:#c22f4e;--no:#08775a}
@media(prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#120f24;--card:#1c1836;--ink:#eeebff;--muted:#aaa4cc;--line:#373060;--accent:#a08cff;--yes:#ff7b93;--no:#4fd6ab}}
*{box-sizing:border-box}
body{margin:0;padding:24px 16px;background:var(--bg);color:var(--ink);font:500 15px/1.5 "Bricolage Grotesque",system-ui,sans-serif}
.wrap{max-width:960px;margin:auto}
h1{font-size:clamp(2rem,6vw,3.4rem);font-weight:800;margin:0;letter-spacing:-.02em}
p{color:var(--muted);margin:4px 0 20px}
.cols{display:flex;flex-wrap:wrap;gap:20px;align-items:flex-start}
.card{background:var(--card);border-radius:24px;padding:22px}
.inputs{flex:1 1 380px}
.side{flex:1 1 300px;position:sticky;top:16px;text-align:center}
button{font:inherit;cursor:pointer;border-radius:99px;border:2px solid var(--accent);background:none;color:var(--ink);padding:8px 16px;margin:0 6px 14px 0}
.go{width:100%;background:var(--accent);color:var(--card);font-weight:800;font-size:1.15rem;padding:13px;margin:10px 0 0}
.row{display:grid;grid-template-columns:1fr 92px;gap:2px 12px;padding:10px 0;border-top:1px solid var(--line)}
.row small{color:var(--muted);font-weight:500}
input{font:inherit;accent-color:var(--accent)}
input[type=number]{width:100%;padding:6px 8px;border:1px solid var(--line);border-radius:10px;background:var(--bg);color:var(--ink)}
input[type=range]{grid-column:1/-1;width:100%}
svg{touch-action:none;width:100%;max-width:340px;overflow:visible}
svg text{fill:var(--muted);font-size:11px}
#result{min-height:58px;margin-top:14px;font-size:1.35rem;font-weight:800;color:var(--muted)}
#result.yes{color:var(--yes)}#result.no{color:var(--no)}
footer{color:var(--muted);font-size:.85rem;margin-top:16px}
@media(max-width:720px){.side{position:static}}
header{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:12px}
header .art{width:200px;margin:auto}
.ic{font-size:1.4rem;margin-right:8px}
#face{width:90px;display:block;margin:12px auto 0;color:var(--muted)}
#face.yes{color:var(--yes)}#face.no{color:var(--no)}
</style>
</head>
<body>
<div class="wrap">
<header>
<div>
<h1>GlucoShape</h1>
<p>Move a slider or drag a point on the chart. The result updates as you go.</p>
</div>
<svg class="art" viewBox="0 0 220 170" aria-hidden="true">
<circle cx="115" cy="85" r="78" fill="#5b3df5" opacity=".15"/>
<path d="M110 14C85 52 62 78 62 108a48 48 0 0 0 96 0c0-30-23-56-48-94Z" fill="#f0527a"/>
<path d="M80 108a30 30 0 0 0 20 28" fill="none" stroke="#fff" stroke-width="7" stroke-linecap="round" opacity=".6"/>
<path d="M14 112h62l12-28 18 52 16-38 10 14h74" fill="none" stroke="#5b3df5" stroke-width="6" stroke-linejoin="round" stroke-linecap="round"/>
<circle cx="182" cy="40" r="11" fill="#ffc247"/><circle cx="36" cy="52" r="7" fill="#22b895"/>
</svg>
</header>
<div class="cols">
<form class="card inputs" id="form">
  <button type="button" data-s="1,89,66,23,94,28.1,0.167,21">Sample A</button>
  <button type="button" data-s="6,148,72,35,0,33.6,0.627,50">Sample B</button>
  <button type="reset">Reset</button>
  {% for name, (label, hint, step, top, example) in fields.items() %}
  <div class="row">
    <label for="{{ name }}"><span class="ic" aria-hidden="true">{{ icons[loop.index0] }}</span>{{ label }}<br><small>{{ hint }}</small></label>
    <input type="number" id="{{ name }}" name="{{ name }}" min="0" max="{{ top }}" step="{{ step }}" value="{{ example }}" required>
    <input type="range" min="0" max="{{ top }}" step="{{ step }}" value="{{ example }}" aria-label="{{ label }} slider">
  </div>
  {% endfor %}
</form>
<div class="card side">
  <svg id="shape" viewBox="-160 -135 320 270" role="img" aria-label="Chart of the eight input values"></svg>
  <small>Each spoke shows a value relative to its slider maximum.</small>
  
  <svg id="face" viewBox="0 0 100 100" aria-hidden="true">
<circle cx="50" cy="50" r="44" fill="currentColor" opacity=".18"/><circle cx="50" cy="50" r="34" fill="currentColor"/>
<circle cx="39" cy="43" r="4" fill="#fff"/><circle cx="61" cy="43" r="4" fill="#fff"/>
<path id="mouth" d="M38 64H62" fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round"/>
</svg>
  <div id="result" aria-live="polite">Your result appears here</div>
</div>
</div>
<footer>For learning purposes only. This is not a medical diagnosis.</footer>
</div>
<script>
const form=document.getElementById('form'),out=document.getElementById('result'),svg=document.getElementById('shape');
const nums=[...form.querySelectorAll('[type=number]')],bars=[...form.querySelectorAll('[type=range]')];
const names=['Pregnancies','Glucose','Pressure','Skin','Insulin','BMI','Pedigree','Age'];
let version=0,timer,drag=null;
const pt=(i,r)=>{const a=i*Math.PI/4-Math.PI/2;return [Math.cos(a)*r,Math.sin(a)*r]};
function draw(){
  let h='';
  [33,66,100].forEach(r=>h+=`<polygon points="${names.map((_,i)=>pt(i,r))}" fill="none" stroke="var(--line)"/>`);
  names.forEach((n,i)=>{const [x,y]=pt(i,118);h+=`<text x="${x}" y="${y+4}" text-anchor="middle">${n}</text>`});
  const p=nums.map((e,i)=>pt(i,100*Math.min(1,Math.max(0,e.value/e.max))));
  svg.innerHTML=h+`<polygon points="${p}" fill="var(--accent)" fill-opacity=".3" stroke="var(--accent)" stroke-width="3"/>`+p.map(([x,y])=>`<circle cx="${x}" cy="${y}" r="7" fill="var(--accent)" style="cursor:grab"/>`).join('');
}
const face=document.getElementById('face');
function mood(c){face.setAttribute('class',c);document.getElementById('mouth').setAttribute('d',c==='yes'?'M38 68Q50 56 62 68':c==='no'?'M37 60Q50 74 63 60':'M38 64H62')}
function changed(){mood('');version++;draw();clearTimeout(timer);timer=setTimeout(()=>{if(form.checkValidity())form.requestSubmit();else{out.className='';out.textContent='Check the highlighted values'}},200)}
nums.forEach((n,i)=>{
  n.oninput=()=>{bars[i].value=n.value;changed()};
  bars[i].oninput=()=>{n.value=bars[i].value;changed()};
});
form.querySelectorAll('[data-s]').forEach(b=>b.onclick=()=>{
  b.dataset.s.split(',').forEach((v,i)=>{nums[i].value=bars[i].value=v});changed();
});
function move(e){
  if(drag===null)return;
  const q=new DOMPoint(e.clientX,e.clientY).matrixTransform(svg.getScreenCTM().inverse());
  const [ax,ay]=pt(drag,1),n=nums[drag];
  bars[drag].value=Math.min(1,Math.max(0,(q.x*ax+q.y*ay)/100))*n.max;
  n.value=bars[drag].value;changed();
}
svg.onpointerdown=e=>{
  const q=new DOMPoint(e.clientX,e.clientY).matrixTransform(svg.getScreenCTM().inverse());
  drag=(Math.round((Math.atan2(q.y,q.x)+Math.PI/2)/(Math.PI/4))+8)%8;
  svg.setPointerCapture(e.pointerId);move(e);
};
svg.onpointermove=move;
svg.onpointerup=svg.onpointercancel=()=>drag=null;
form.onreset=()=>setTimeout(changed);
async function predict(){
  const res=await fetch('/predict',{method:'POST',body:new FormData(form)});
  if(!res.ok)throw new Error();
  return (await res.json()).prediction;
}
form.onsubmit=async e=>{
  e.preventDefault();
  const mine=++version;
  try{
    const y=await predict();
    if(mine!==version)return;
    out.className=y?'yes':'no';mood(out.className);
    out.textContent=y?'The model predicts diabetes':'The model predicts no diabetes';
  }catch{out.className='yes';out.textContent='No result. Check that the app is running and all fields are valid.'}
};
changed();
</script>
</body>
</html>
"""


@app.route("/")
def home():
    return render_template_string(PAGE, fields=FIELDS, icons=["🤰","🩸","💓","📏","💉","⚖️","🧬","🎂"])


@app.route("/predict", methods=["POST"])
def predict():
    try:
        row = {name: float(request.form[name]) for name in model.feature_names_in_}
    except (KeyError, ValueError):
        return jsonify(error="Enter a number in all eight fields."), 400
    return jsonify(prediction=int(model.predict(pd.DataFrame([row]))[0]))


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
