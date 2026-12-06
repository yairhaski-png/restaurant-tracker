#!/usr/bin/env python3
"""Build one self-contained HTML page: the simulator + scenarios + a tracker running in the page + the checker panel.

  python3 build_artifact.py /path/to/restaurant_sim.html  out.html

The input is the friend's simulator (with CDN script tags). Scenarios are added first (patch_simulator.py).
"""
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import patch_simulator  # noqa: E402


def once(html, old, new, what):
    if html.count(old) != 1:
        raise SystemExit(f"build failed: {what} found {html.count(old)} times")
    return html.replace(old, new)


def drop_div(html, marker):
    """Remove the <div> that starts with `marker`, with everything inside it."""
    start = html.index(marker)
    depth, i = 0, start
    while True:
        o, c = html.find("<div", i), html.find("</div>", i)
        if o != -1 and o < c:
            depth += 1
            i = o + 4
        else:
            depth -= 1
            i = c + 6
            if depth == 0:
                break
    end = i
    while end < len(html) and html[end] in " \n":
        end += 1
    return html[:start] + html[end:]


def trim(html):
    """Take out what cannot work inside the Claude app (video streaming to a local server, dataset export,
    recording) and what has nothing to do with the tracker (the menu)."""
    for tab in ("menu", "data", "stream"):
        label = {"menu": "תפריט", "data": "דאטהסט", "stream": "שידור"}[tab]
        html = once(html, f'<button data-t="{tab}">{label}</button>', "", f"{tab} tab")
        html = drop_div(html, f'<div class="pane" id="p-{tab}" hidden>')
    html = re.sub(r'<script src="[^"]*jszip[^"]*"></script>\n?', "", html)
    a = html.index("/* ---------------- capture (for dataset")
    z = html.index("/* ---------------- UI ---------------- */")
    html = html[:a] + html[z:]
    html = once(html, ";if(b.dataset.t==='stream')streamUI()", "", "stream tab handler")
    html = once(html, ";$('#dsGo').onclick=exportDataset;$('#recGo').onclick=record;", ";", "dataset buttons")
    for ident in ("#menuList", "#clsList"):
        lines = html.split("\n")
        keep = [ln for ln in lines if not ln.startswith(f"$('{ident}')")]
        if len(keep) != len(lines) - 1:
            raise SystemExit(f"build failed: {ident} line")
        html = "\n".join(keep)
    html = once(html, "$('#recCam').innerHTML=cams.map((c,i)=>`<option value=\"${i}\">${i+1}</option>`).join('');if(!$('#p-stream').hidden)streamUI()}", "}", "camera list")
    html = html.replace("buildScene,RESTS,capture,labels", "buildScene,RESTS,labels")
    html = html.replace("randomize,restoreLights,updateLighting,rnd,", "updateLighting,rnd,")
    return html


CSS = """
.app{grid-template-rows:auto minmax(0,1fr) auto!important}
.vchip{padding:4px 14px;border-radius:99px;font-weight:700;font-size:15px;background:#2a3342;color:var(--ink)}
.vchip.ok{background:#3fb27f;color:#04150d}.vchip.wait{background:#e0a82e;color:#1b1303}.vchip.bad{background:#e5484d;color:#fff}
#vp{border-top:2px solid var(--line);background:var(--panel);height:270px;display:grid;grid-template-columns:minmax(0,1fr) 320px;min-height:0}
#vp.collapsed{height:0;border:0;overflow:hidden}
#vleft{display:grid;grid-template-rows:auto minmax(0,1fr);min-height:0;border-inline-end:1px solid var(--line)}
#vsteps{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;padding:8px 10px}
.vstep{border:1px solid var(--line);border-radius:8px;padding:6px 9px;background:#121821}
.vstep .h{font-size:12px;color:var(--mute)}.vstep .v{font-weight:700;margin-top:2px}.vstep .d{font-size:12px;color:var(--mute);margin-top:2px}
.vstep.ok{border-color:#3fb27f}.vstep.ok .v{color:#3fb27f}.vstep.wait{border-color:#e0a82e}.vstep.wait .v{color:#e0a82e}.vstep.bad{border-color:#e5484d}.vstep.bad .v{color:#e5484d}
#vtbl{overflow:auto;padding:0 10px 8px}#vtbl table{width:100%;border-collapse:collapse;font-size:13px}
#vtbl th,#vtbl td{text-align:start;padding:4px 6px;border-bottom:1px solid var(--line);white-space:nowrap}
#vtbl th{color:var(--mute);font-weight:500;position:sticky;top:0;background:var(--panel)}
#vtbl td.res{font-weight:700}#vtbl tr.ok td.res{color:#3fb27f}#vtbl tr.wait td.res{color:#e0a82e}#vtbl tr.bad td.res{color:#e5484d}#vtbl tr.bad{background:rgba(229,72,77,.10)}
.note{color:var(--mute);font-size:12px;white-space:normal;font-weight:400}
#vfeedwrap{display:grid;grid-template-rows:auto minmax(0,1fr);min-height:0}
#vfeedwrap h4{margin:0;padding:8px 10px 4px;font-size:13px;color:var(--mute);font-weight:600}
#vfeed{overflow:auto;padding:0 10px 8px;font-size:13px}#vfeed div{padding:3px 0;border-bottom:1px solid #1d2530}
.tag{display:inline-block;border-radius:4px;padding:0 5px;font-size:11px;font-weight:700;margin-inline-end:5px}
.tag.sim{background:#4a8fe0;color:#fff}.tag.sys{background:#3fb27f;color:#04150d}.tag.alert{background:#f0802a;color:#1b1006}
.tm{color:var(--mute);direction:ltr;unicode-bidi:embed;margin-inline-end:5px}
.tsel{border-color:#fff!important;background:#26303a}.tneed{border-color:#f0802a}.tstale{opacity:.65}.why{margin-top:4px;line-height:1.5;border-top:1px dashed var(--line);padding-top:4px}#trv.on{background:#2b3a4d;border-color:var(--occ)}
@media(max-width:900px){#vp{height:auto;grid-template-columns:1fr}#vleft{border:0}#vtbl{max-height:320px}#vfeed{max-height:220px}#vsteps{grid-template-columns:1fr}}
"""

PANEL = """
  <section id="vp">
    <div id="vleft"><div id="vsteps"></div><div id="vtbl"></div></div>
    <div id="vfeedwrap"><h4><span class="tmpb">זמני</span> <span class="tmp">מה קורה עכשיו: אמת מהסימולטור מול תגובת המערכת</span></h4><div id="vfeed"></div></div>
  </section>
"""


def build(sim_html: str) -> str:
    html = patch_simulator.patch(sim_html).replace(
        '<script src="three.min.js"></script>',
        '<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>')
    js = (HERE / "app_tracker.js").read_text(encoding="utf-8")
    html = once(html, "<h1>סימולטור מסעדה</h1>", "<h1>סימולטור מסעדה + מערכת מעקב</h1>", "title")
    html = once(html, '<div class="clock" id="clock">12:00</div>',
                '<span id="waitChip" class="opchip" hidden><small>המתנה</small><b id="waitVal">—</b></span>'
                '<span id="longestChip" class="opchip" hidden><small>הכי ארוך</small><b id="longestVal">—</b></span>'
                '<span id="verdict" class="vchip">בודק…</span><span id="vacc" class="small mute"></span><button id="vtoggle" class="small">הסתר אימות</button>\n  <div class="clock" id="clock">12:00</div>', "header")
    html = once(html, '<button data-t="scn">', '<button data-t="sys">מערכת</button><button data-t="scn">', "tab")
    html = once(html, '<div class="pane" id="p-scn" hidden>', '<div class="pane" id="p-sys" hidden></div>\n    <div class="pane" id="p-scn" hidden>', "pane")
    html = once(html, "</main>", "</main>" + PANEL, "main end")
    html = once(html, '<button id="lbl" aria-pressed="false">', '<button id="trv" aria-pressed="false">👁 מה המערכת רואה</button>\n      <button id="lbl" aria-pressed="false">', "view button")
    html = once(html, "return[{cam:cams[+VIEW],x:0,y:0,w:W,h:H,i:+VIEW}]}",
                "return[(()=>{if(!window.__trShow)return{cam:cams[+VIEW],x:0,y:0,w:W,h:H,i:+VIEW};let w=W,h=W*3/4;if(h>H){h=H;w=H*4/3}return{cam:cams[+VIEW],x:(W-w)/2,y:(H-h)/2,w,h,i:+VIEW}})()]}", "single view")
    html = once(html, "if(v.i>=0){ovx.fillStyle='rgba(0,0,0,.5)';", "if(v.i>=0&&window.__trShow&&window.__trReady)trDraw(v,top);if(v.i>=0){ovx.fillStyle='rgba(0,0,0,.5)';", "draw hook")
    html = once(html, ".scn-card{padding:8px 10px}", ".scn-card{padding:8px 10px}" + CSS.replace("\n", ""), "css")
    html = once(html, "function refreshCamsUI(){if(window.__scnReady){scnTop();scnList(true)}",
                "function refreshCamsUI(){if(window.__trReady){trReset();TR.sig=''}if(window.__scnReady){scnTop();scnList(true)}", "refresh")
    html = once(html, "window.__sim={get SCN()", js + "\n$('#tabs button[data-t=\"scn\"]').click();\nwindow.__sim={get SCN()", "hook")
    return trim(html)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    src = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")
    pathlib.Path(sys.argv[2]).write_text(build(src), encoding="utf-8")
    print("built", sys.argv[2])
