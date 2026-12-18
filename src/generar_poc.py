"""DSC409 P2 — Genera la PoC interactiva HTML a partir de las evidencias.

La PoC es un único archivo HTML autocontenido (sin red ni bibliotecas
externas) que permite explorar las predicciones de validación ya calculadas
por arquitectura, semilla y umbral. No entrena ni predice: solo recalcula
métricas sobre las puntuaciones existentes. El umbral científico oficial es 0.5.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p2_experimento as P2  # noqa: E402

SALIDA = P2.ROOT / "poc" / "PoC_P2_Equipo007_v2.html"


def datos(evidencia: str | Path) -> dict:
    ev = Path(evidencia)
    val = pd.read_csv(ev / "validacion_p2.csv")
    pred = pd.read_csv(ev / "predicciones_validacion_p2.csv")
    meta = json.loads((ev / "bitacora.json").read_text(encoding="utf-8"))
    base = pred[(pred.modelo == "Lineal") & (pred.seed == 17)]
    out = dict(row_id=base.row_id.tolist(), target=base.target.tolist(), modelos=P2.MODELOS,
               seeds=sorted(int(s) for s in val.seed.unique()), scores={}, oficial={},
               sha256=meta["sha256_normalized_csv"], versiones=dict(python=meta["python"], sklearn=meta["sklearn"],
                                                                    numpy=meta["numpy"]),
               parametros={m: int(val[val.modelo == m].parameters.iloc[0]) for m in P2.MODELOS})
    for (m, s), g in pred.groupby(["modelo", "seed"]):
        assert g.row_id.tolist() == out["row_id"], "Orden de filas distinto entre corridas"
        out["scores"][f"{m}|{s}"] = [float(f"{x:.12g}") for x in g.score]
        r = val[(val.modelo == m) & (val.seed == s)].iloc[0]
        out["oficial"][f"{m}|{s}"] = {k: (float(r[k]) if k in P2.B.METRICS else int(r[k]))
                                      for k in P2.B.METRICS + ["TN", "FP", "FN", "TP"]}
    return out


PLANTILLA = r"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PoC P2 — Equipo 007 · DSC409 (exploración de resultados de validación)</title>
<style>
.viz-root{color-scheme:light;--surface-1:#ffffff;--surface-2:#f5f5f4;--border:#dddddd;--text-primary:#191919;
--text-secondary:#666666;--s1:#257de0;--s2:#f47230;--s3:#00b894;--warn-bg:#fff4e0;--warn-ink:#7a4b00;--cm:#257de0}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;--surface-1:#191919;
--surface-2:#242424;--border:#3a3a3a;--text-primary:#efefef;--text-secondary:#9c9c9c;--s1:#338ced;--s2:#e76624;--s3:#00a888;
--warn-bg:#3a2a0a;--warn-ink:#ffd38a;--cm:#338ced}}
*{box-sizing:border-box}body{margin:0;font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
.viz-root{background:var(--surface-1);color:var(--text-primary);min-height:100vh;padding:20px;max-width:1100px;margin:auto}
h1{font-size:20px;margin:0 0 4px}h2{font-size:15px;margin:0 0 8px}.sub{color:var(--text-secondary);font-size:13px}
.aviso{background:var(--warn-bg);color:var(--warn-ink);border-radius:8px;padding:10px 14px;font-size:13px;margin:14px 0;line-height:1.45}
.fila{display:flex;flex-wrap:wrap;gap:14px;align-items:center;margin:12px 0}
.ctrl{display:flex;gap:6px;align-items:center;font-size:13px}
button.m{border:1px solid var(--border);background:var(--surface-2);color:var(--text-primary);border-radius:6px;padding:6px 10px;cursor:pointer;font-size:13px}
button.m[aria-pressed="true"]{outline:2px solid var(--text-primary)}
.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px;vertical-align:middle}
select,input[type=range]{accent-color:var(--s1)}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(310px,1fr));gap:16px}
.card{background:var(--surface-2);border-radius:10px;padding:14px}
.tiles{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}
.tile{background:var(--surface-1);border-radius:8px;padding:8px 10px}.tile .v{font-size:20px;font-weight:600}
.tile .k{font-size:11px;color:var(--text-secondary)}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:5px 6px;border-bottom:1px solid var(--border);text-align:right}
th:first-child,td:first-child{text-align:left}.cm td{text-align:center;font-weight:600;width:33%;height:48px}
.cm th{font-weight:400;color:var(--text-secondary);text-align:center}svg text{fill:var(--text-secondary);font-size:11px}
.pie{font-size:12px;color:var(--text-secondary);margin-top:18px;line-height:1.5}
.tag{font-size:11px;border:1px solid var(--border);border-radius:10px;padding:1px 7px;margin-left:6px}
</style>
</head>
<body>
<div class="viz-root">
<h1>PoC P2 · Detección temprana del riesgo de abandono: Lineal, MLP16 y RBF16</h1>
<div class="sub">Universidad del Sur · Doctorado en Sistemas Computacionales · DSC409 · Equipo 007 · versión 2.1-rc1</div>
<div class="aviso" role="note"><strong>Demostración académica, no un sistema validado.</strong>
Muestra predicciones ya calculadas sobre la partición de <strong>validación</strong> (885 registros de UCI 697, Portugal)
y no sirve para decidir sobre estudiantes reales. El <strong>umbral científico oficial es 0.5</strong>; mover el control solo
ilustra el compromiso entre sensibilidad y precisión. La prueba reservada no se usa. Los resultados provienen de una
reconstrucción generada con asistencia de IA el 2026-12-18, no de la ejecución original del equipo en Colab.</div>

<div class="fila">
 <div class="ctrl" id="modelos" role="group" aria-label="Arquitectura"></div>
 <label class="ctrl">Semilla <select id="seed"></select></label>
 <label class="ctrl">Umbral <input type="range" id="thr" min="0.05" max="0.95" step="0.01" value="0.5" aria-label="Umbral">
  <strong id="thrv">0.50</strong><span id="oficial" class="tag">oficial</span></label>
 <button class="m" id="reset">Restablecer 0.5</button>
</div>

<div class="grid">
 <div class="card"><h2 id="titulo"></h2>
  <div class="tiles" id="tiles"></div>
  <h2 style="margin-top:14px">Matriz de confusión</h2>
  <table class="cm" aria-label="Matriz de confusión"><tr><th></th><th>Predice no abandono</th><th>Predice abandono</th></tr>
  <tr><th>Observado no abandono</th><td id="tn"></td><td id="fp"></td></tr>
  <tr><th>Observado abandono</th><td id="fn"></td><td id="tp"></td></tr></table>
 </div>
 <div class="card"><h2>Curva precisión–sensibilidad (validación)</h2>
  <svg id="pr" viewBox="0 0 360 300" width="100%" role="img" aria-label="Curvas precisión-sensibilidad"></svg>
  <div class="sub" id="leyenda"></div>
 </div>
</div>

<div class="card" style="margin-top:16px"><h2>Comparación de arquitecturas (misma semilla y umbral)</h2>
<table id="tabla"><thead><tr><th>Modelo</th><th>Parámetros</th><th>AP</th><th>F1</th><th>Sensibilidad</th><th>Precisión</th>
<th>Exactitud</th><th>VP</th><th>FP</th><th>FN</th><th>VN</th></tr></thead><tbody></tbody></table>
<div class="sub" style="margin-top:6px">AP no depende del umbral. Al umbral 0.5 las cifras coinciden con
<code>resultados/p2/reconstruccion/validacion_p2.csv</code> (se verifica al cargar: <span id="verif"></span>).</div>
</div>

<div class="pie">Datos: Realinho et al., <em>Predict Students' Dropout and Academic Success</em>, UCI 697,
doi:10.24432/C5MC89, CC BY 4.0. SHA-256 normalizado: <code id="sha"></code>. Entorno: <span id="ver"></span>.
Etiqueta: Dropout = 1; Graduate o Enrolled = 0. Las puntuaciones no son probabilidades calibradas.</div>
</div>
<script id="datos" type="application/json">__DATOS__</script>
<script>
"use strict";
const D = JSON.parse(document.getElementById("datos").textContent);
const COL = {Lineal:"var(--s1)", MLP16:"var(--s2)", RBF16:"var(--s3)"};
const y = D.target, P = y.reduce((a,b)=>a+b,0);
let modelo = "Lineal", seed = 17, thr = 0.5;
function metr(s, t){let tp=0,fp=0,fn=0,tn=0;for(let i=0;i<s.length;i++){const p=s[i]>=t?1:0;
 if(p&&y[i])tp++;else if(p)fp++;else if(y[i])fn++;else tn++;}
 const rec=tp/(tp+fn),pre=tp+fp?tp/(tp+fp):0,f1=pre+rec?2*pre*rec/(pre+rec):0;
 return {TP:tp,FP:fp,FN:fn,TN:tn,recall:rec,precision:pre,F1:f1,accuracy:(tp+tn)/s.length};}
function ap(s){const o=s.map((v,i)=>[v,y[i]]).sort((a,b)=>b[0]-a[0]);let tp=0,fp=0,prev=0,r=0,i=0;
 while(i<o.length){let j=i;while(j<o.length&&o[j][0]===o[i][0]){tp+=o[j][1];fp+=1-o[j][1];j++;}
 const rc=tp/P;r+=(rc-prev)*(tp/(tp+fp));prev=rc;i=j;}return r;}
function curva(s){const o=s.map((v,i)=>[v,y[i]]).sort((a,b)=>b[0]-a[0]);const pts=[];let tp=0,fp=0;
 for(let i=0;i<o.length;i++){tp+=o[i][1];fp+=1-o[i][1];if(i===o.length-1||o[i+1][0]!==o[i][0])pts.push([tp/P,tp/(tp+fp)]);}return pts;}
const f4=x=>x.toFixed(4);
const sc=(m,s)=>D.scores[m+"|"+s];
function verificar(){let ok=true,n=0;for(const k in D.oficial){const [m,s]=k.split("|");const a=metr(sc(m,s),0.5),o=D.oficial[k];
 ok=ok&&["TP","FP","FN","TN"].every(c=>a[c]===o[c])&&["F1","recall","precision","accuracy"].every(c=>Math.abs(a[c]-o[c])<1e-9)
 &&Math.abs(ap(sc(m,s))-o.AP)<1e-9;n++;}
 document.getElementById("verif").textContent=ok?`coinciden las ${n} corridas`:"DIFERENCIAS DETECTADAS";return ok;}
function dibujar(){
 const s=sc(modelo,seed),m=metr(s,thr),a=D.oficial[modelo+"|"+seed].AP;
 document.getElementById("thrv").textContent=thr.toFixed(2);
 document.getElementById("oficial").style.visibility=Math.abs(thr-0.5)<1e-9?"visible":"hidden";
 document.getElementById("titulo").innerHTML=`<span class="dot" style="background:${COL[modelo]}"></span>${modelo} · semilla ${seed} · umbral ${thr.toFixed(2)}`;
 const al=m.TP+m.FP;
 document.getElementById("tiles").innerHTML=[["AP (sin umbral)",f4(a)],["F1",f4(m.F1)],["Sensibilidad",f4(m.recall)],
  ["Precisión",f4(m.precision)],["Exactitud",f4(m.accuracy)],["Alertas",`${al} de 885`]]
  .map(([k,v])=>`<div class="tile"><div class="k">${k}</div><div class="v">${v}</div></div>`).join("");
 for(const c of ["tn","fp","fn","tp"])document.getElementById(c).textContent=m[c.toUpperCase()];
 const max=Math.max(m.TN,m.FP,m.FN,m.TP);
 for(const c of ["tn","fp","fn","tp"]){const v=m[c.toUpperCase()]/max;const td=document.getElementById(c);
  td.style.background=`color-mix(in srgb, var(--cm) ${Math.round(12+68*v)}%, var(--surface-1))`;td.style.color=v>.55?"#fff":"var(--text-primary)";}
 const tb=document.querySelector("#tabla tbody");tb.innerHTML=D.modelos.map(mm=>{const q=metr(sc(mm,seed),thr);
  return `<tr${mm===modelo?' style="font-weight:600"':""}><td><span class="dot" style="background:${COL[mm]}"></span>${mm}</td><td>${D.parametros[mm]}</td>
  <td>${f4(D.oficial[mm+"|"+seed].AP)}</td><td>${f4(q.F1)}</td><td>${f4(q.recall)}</td><td>${f4(q.precision)}</td><td>${f4(q.accuracy)}</td>
  <td>${q.TP}</td><td>${q.FP}</td><td>${q.FN}</td><td>${q.TN}</td></tr>`;}).join("");
 const W=360,H=300,L=40,B=34,T=10,R=12,X=v=>L+v*(W-L-R),Yp=v=>T+(1-v)*(H-T-B);let g="";
 for(const v of [0,.2,.4,.6,.8,1]){g+=`<line x1="${L}" x2="${W-R}" y1="${Yp(v)}" y2="${Yp(v)}" stroke="var(--border)"/><text x="${L-6}" y="${Yp(v)+4}" text-anchor="end">${v}</text>`;
  g+=`<text x="${X(v)}" y="${H-B+16}" text-anchor="middle">${v}</text>`;}
 g+=`<text x="${(W+L)/2}" y="${H-2}" text-anchor="middle">Sensibilidad</text><text x="12" y="${H/2}" transform="rotate(-90 12 ${H/2})" text-anchor="middle">Precisión</text>`;
 g+=`<line x1="${L}" x2="${W-R}" y1="${Yp(P/885)}" y2="${Yp(P/885)}" stroke="var(--text-secondary)" stroke-dasharray="4 3"/>`;
 for(const mm of D.modelos){const pts=curva(sc(mm,seed));const sel=mm===modelo;
  g+=`<polyline fill="none" stroke="${COL[mm]}" stroke-width="${sel?2.5:1.2}" opacity="${sel?1:.45}" points="${pts.map(p=>X(p[0]).toFixed(1)+","+Yp(p[1]).toFixed(1)).join(" ")}"/>`;}
 const o=metr(s,0.5);g+=`<circle cx="${X(o.recall)}" cy="${Yp(o.precision)}" r="5" fill="var(--surface-1)" stroke="${COL[modelo]}" stroke-width="2"><title>Umbral oficial 0.5</title></circle>`;
 g+=`<circle cx="${X(m.recall)}" cy="${Yp(m.precision)}" r="6" fill="${COL[modelo]}" stroke="var(--surface-1)" stroke-width="2"><title>Umbral ${thr.toFixed(2)}: sensibilidad ${f4(m.recall)}, precisión ${f4(m.precision)}</title></circle>`;
 document.getElementById("pr").innerHTML=g;
 document.getElementById("leyenda").innerHTML=D.modelos.map(mm=>`<span class="dot" style="background:${COL[mm]}"></span>${mm}`).join(" &nbsp; ")+
  " &nbsp; - - prevalencia 0.3209 &nbsp; ○ umbral 0.5 &nbsp; ● umbral elegido";}
const mc=document.getElementById("modelos");
for(const m of D.modelos){const b=document.createElement("button");b.className="m";b.innerHTML=`<span class="dot" style="background:${COL[m]}"></span>${m}`;
 b.setAttribute("aria-pressed",m===modelo);b.onclick=()=>{modelo=m;[...mc.children].forEach(x=>x.setAttribute("aria-pressed",x===b));dibujar();};mc.appendChild(b);}
const ss=document.getElementById("seed");for(const s of D.seeds){const o=document.createElement("option");o.value=s;o.textContent=s;ss.appendChild(o);}
ss.value=seed;ss.onchange=()=>{seed=+ss.value;dibujar();};
const th=document.getElementById("thr");th.oninput=()=>{thr=+th.value;dibujar();};
document.getElementById("reset").onclick=()=>{thr=0.5;th.value=0.5;dibujar();};
document.getElementById("sha").textContent=D.sha256;
document.getElementById("ver").textContent=`Python ${D.versiones.python}, scikit-learn ${D.versiones.sklearn}, NumPy ${D.versiones.numpy}`;
if(typeof window!=="undefined")window.__POC_VERIFICADA__=verificar();
dibujar();
</script>
</body>
</html>
"""


def generar(evidencia: str | Path = P2.EVIDENCIA, salida: str | Path = SALIDA) -> Path:
    salida = Path(salida)
    salida.parent.mkdir(parents=True, exist_ok=True)
    js = json.dumps(datos(evidencia), separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    salida.write_text(PLANTILLA.replace("__DATOS__", js), encoding="utf-8")
    return salida


def main(argv=None):
    ap = argparse.ArgumentParser(description="Genera la PoC HTML de P2 desde las evidencias.")
    ap.add_argument("--evidencia", default=str(P2.EVIDENCIA))
    ap.add_argument("--salida", default=str(SALIDA))
    a = ap.parse_args(argv)
    print(generar(a.evidencia, a.salida))


if __name__ == "__main__":
    main()
