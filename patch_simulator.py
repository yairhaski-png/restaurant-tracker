#!/usr/bin/env python3
"""Add scenario controls to the friend's restaurant simulator.

Usage:  python3 patch_simulator.py /path/to/restaurant_sim.html

It keeps a backup next to the file (restaurant_sim.orig.html) and is safe to run twice.
What it adds: a "scenarios" tab with buttons to seat a party, make waiters ignore a table,
request the bill, leave now, make a table dirty, clean it, send waiters on break and cut a
camera. The original behaviour is unchanged until a button is pressed.
"""
import pathlib
import shutil
import sys

HERE = pathlib.Path(__file__).resolve().parent
MARK = "/*SCN-BEGIN*/"


def replace_once(html: str, old: str, new: str, what: str) -> str:
    n = html.count(old)
    if n != 1:
        raise SystemExit(f"patch failed: expected 1 match for '{what}', found {n}. "
                         "The simulator file looks different from the one this patch was written for.")
    return html.replace(old, new)


CSS = (".scn-row{display:flex;flex-wrap:wrap;gap:6px;margin:6px 0}"
       ".scn-card{padding:8px 10px}.scn-head{margin-bottom:4px}"
       ".scn-row button{min-height:32px;padding:4px 10px;font-size:14px}"
       ".tmp{color:#ffb870!important;border-color:#ffb870!important}select.tmp,button.tmp,label.tmp{outline:1px dashed #ffb870}"
       ".tmpb{display:inline-block;background:#ffcf99;color:#4d2a00;border-radius:4px;padding:0 6px;font-size:11px;font-weight:700;margin-inline:4px;vertical-align:middle}"
       ".tmpnote{color:#ffb870;border:1px dashed #ffb870;border-radius:8px;padding:6px 10px;margin-bottom:8px;font-size:13px}")


def patch(html: str) -> str:
    if MARK in html:
        return html
    js = (HERE / "sim_scenarios.js").read_text(encoding="utf-8")
    html = replace_once(html, '<button data-t="settings">', '<button data-t="scn">תרחישים</button><button data-t="settings">', "tab button")
    html = replace_once(html, '<div class="pane" id="p-settings" hidden>',
                        '<div class="pane" id="p-scn" hidden><div class="tmpnote"><span class="tmpb">זמני</span> כלי בדיקה של הסימולטור, לא חלק מהמוצר</div><div id="scnTop"></div><div id="scnList"></div></div>\n    <div class="pane" id="p-settings" hidden>', "pane")
    html = replace_once(html, ".pane[hidden]{display:none}", ".pane[hidden]{display:none}" + CSS, "css")
    html = replace_once(html, "const CFG={speed:15,running:true,thWait:300,thBill:240,thDirty:300,waiters:3,att:120,traffic:1,hard:true,fps:5};",
                        (HERE / "sim_hall30.js").read_text(encoding="utf-8") + "\nconst CFG={speed:15,running:true,thWait:300,thBill:240,thDirty:300,waiters:3,att:120,traffic:1,hard:true,fps:5};\nconst SCN={off:{},ignoreNew:false,n:2,pause:false,sig:''};", "CFG")
    html = replace_once(html, "${esc(r.name)} · ${r.tables.length} שולחנות</option>", "${esc(r.name)}</option>", "restaurant labels")
    html = replace_once(html, "function nextTask(w){\n", "function nextTask(w){\n if(SCN.pause)return null;\n", "nextTask head")
    html = replace_once(html, "const cand=S.tables.filter(t=>!t.claim&&((", "const cand=S.tables.filter(t=>!t.claim&&!t.ignore&&((", "nextTask filter")
    html = replace_once(html, "function seatGroup(g){const n=g.members.length;const free=S.tables.filter(t=>t.state==='EMPTY'",
                        "function seatGroup(g,only){const n=g.members.length;const free=S.tables.filter(t=>(!only||t===only)&&t.state==='EMPTY'", "seatGroup")
    html = replace_once(html, "t.reserved=true;t.group=g;g.table=t;", "t.reserved=true;t.ignore=false;t.group=g;g.table=t;", "seatGroup ignore reset")
    html = replace_once(html, "S.kitchen=S.kitchen.filter(q=>q!==o);S.readyQ.push(o)}", "S.kitchen=S.kitchen.filter(q=>q!==o);if(!o.dead)S.readyQ.push(o)}", "kitchen")
    html = replace_once(html, "for(const cam of cams){const cv=capture(cam,640,480);",
                        "for(const cam of cams){if(SCN.off[cam.userData.id]){per.push({camera_id:cam.userData.id,offline:true,boxes:labels(cam,640,480,pbs).map(l=>({cls:l.cls,cls_name:CLASSES[l.cls],table_id:l.table_id||null,xyxy:l.r.map(Math.round)}))});continue}const cv=capture(cam,640,480);", "stream cams")
    html = replace_once(html, "truthRecord({fps:CFG.fps,cameras:per})", "truthRecord({fps:CFG.fps,cameras:per,scenario:SCN.info()})", "truth extra")
    html = replace_once(html, "function refreshCamsUI(){", "function refreshCamsUI(){if(window.__scnReady){scnTop();scnList(true)}", "refreshCamsUI")
    html = replace_once(html, "window.__sim={", js + "\nwindow.__sim={get SCN(){return SCN},get SCN_A(){return SCN_A},randomize,restoreLights,updateLighting,rnd,", "__sim hook")
    return html


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    path = pathlib.Path(sys.argv[1]).expanduser()
    html = path.read_text(encoding="utf-8")
    if MARK in html:
        print("already patched:", path)
        return
    out = patch(html)
    backup = path.with_name(path.stem + ".orig.html")
    if not backup.exists():
        shutil.copy2(path, backup)
    path.write_text(out, encoding="utf-8")
    print("patched:", path, "(backup:", backup.name + ")")


if __name__ == "__main__":
    main()
