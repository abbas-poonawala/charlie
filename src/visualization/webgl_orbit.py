"""A small Three.js renderer for already-propagated satellite state vectors.

The renderer receives only Skyfield/SGP4 output from ``orbit_tracks``.  It
does not derive, smooth, or invent an orbital curve in the browser.
"""
import html
import json
import math
import pandas as pd
import numpy as np
from functools import lru_cache
from pathlib import Path

import streamlit.components.v1 as components
from src.visualization.keeptrack_tracker import render_keeptrack_tracker


def _points(track, columns, stride=1):
    frame = track.iloc[::stride]
    return frame.loc[:, columns].astype(float).values.tolist()


@lru_cache(maxsize=1)
def _three_source():
    """Use the bundled renderer: browser CDN availability must not gate the UI."""
    path = Path(__file__).resolve().parents[2] / "app" / "static" / "three.min.js"
    return path.read_text(encoding="utf-8")


def render_orbit_scene(track, *, name, norad, title, show_earth, show_orbit,
                       show_ground, show_satellite, speed):
    """Embed an interactive Three.js scene backed by propagated coordinates."""
    stride = max(1, len(track) // 180)
    frame = track.iloc[::stride].copy()
    if not {"x_km","y_km","z_km"}.issubset(frame.columns):
        lat = frame["latitude"].astype(float).map(math.radians)
        lon = frame["longitude"].astype(float).map(math.radians)
        r = 6378.135 + frame["altitude_km"].astype(float)
        frame["x_km"] = r * np.cos(lat) * np.cos(lon)
        frame["y_km"] = r * np.sin(lat)
        frame["z_km"] = r * np.cos(lat) * np.sin(lon)
        rg=6378.135
        frame["ground_x_km"] = rg*np.cos(lat)*np.cos(lon)
        frame["ground_y_km"] = rg*np.sin(lat)
        frame["ground_z_km"] = rg*np.cos(lat)*np.sin(lon)
    payload = {
        "orbit": frame[["x_km","y_km","z_km"]].astype(float).values.tolist(),
        "ground": frame[["ground_x_km","ground_y_km","ground_z_km"]].astype(float).values.tolist(),
        "name": str(name), "norad": str(norad or "SIMULATION"),
        "showEarth": bool(show_earth), "showOrbit": bool(show_orbit),
        "showGround": bool(show_ground), "showSatellite": bool(show_satellite),
        "speed": int(speed),
        "times": [pd.isoformat().replace("+00:00", "Z") for pd in frame["time"]],
    }
    data = json.dumps(payload).replace("<", "\\u003c")
    scene_title = html.escape(title)
    markup = f"""
    <style>
      html,body{{margin:0;background:#07111a;overflow:hidden}} #orbit-shell{{height:640px;position:relative;border:1px solid #1b3445;border-radius:8px;overflow:hidden;background:radial-gradient(circle at 50% 42%,#123247 0,#07111a 42%,#03070c 100%)}}
      #orbit-canvas{{width:100%;height:100%;display:block}} #hud{{position:absolute;left:18px;top:16px;color:#eaf8ff;font-family:Inter,Arial,sans-serif;text-shadow:0 1px 5px #000;pointer-events:none}} #hud small{{display:block;margin-top:4px;color:#8fb3c5;font:11px monospace;letter-spacing:1px}}
      #controls{{position:absolute;right:14px;bottom:14px;display:flex;gap:7px}} button{{border:1px solid #2b718e;border-radius:4px;background:rgba(8,29,42,.9);color:#dff5ff;padding:8px 11px;font:600 11px monospace;cursor:pointer}} button:hover{{background:#15506d}}
      #legend{{position:absolute;left:18px;bottom:16px;color:#98b3c2;font:10px monospace;letter-spacing:.7px}} .dot{{display:inline-block;width:8px;height:8px;border-radius:50%;margin:0 5px 0 12px}} 
    </style>
    <div id="orbit-shell"><div id="hud"><b>{scene_title}</b><small id="telemetry"></small></div><canvas id="orbit-canvas"></canvas><div id="legend"><span class="dot" style="background:#55c7ff"></span>ORBIT <span class="dot" style="background:#4f8194"></span>GROUND TRACK <span class="dot" style="background:#fff"></span>SATELLITE</div><div id="controls"><button id="live">● LIVE</button><button id="pause">❚❚ PAUSE</button><button id="reset">RESET VIEW</button></div></div>
    <script>{_three_source()}</script>
    <script>
      const data = {data}; const scale=6378.135; const canvas=document.getElementById('orbit-canvas');
      const renderer=new THREE.WebGLRenderer({{canvas,antialias:true,alpha:true}}); renderer.setPixelRatio(Math.min(devicePixelRatio,2));
      const scene=new THREE.Scene(); const camera=new THREE.PerspectiveCamera(42,1,.01,200); let yaw=.8,pitch=.45,distance=5; let dragging=false,lastX=0,lastY=0;
      function setCamera(){{camera.position.set(distance*Math.cos(pitch)*Math.cos(yaw),distance*Math.sin(pitch),distance*Math.cos(pitch)*Math.sin(yaw));camera.lookAt(0,0,0);}}
      setCamera(); canvas.addEventListener('pointerdown',e=>{{dragging=true;lastX=e.clientX;lastY=e.clientY;canvas.setPointerCapture(e.pointerId);}}); canvas.addEventListener('pointermove',e=>{{if(!dragging)return;yaw-=(e.clientX-lastX)*.008;pitch=Math.max(-1.45,Math.min(1.45,pitch-(e.clientY-lastY)*.008));lastX=e.clientX;lastY=e.clientY;setCamera();}}); canvas.addEventListener('pointerup',()=>dragging=false); canvas.addEventListener('wheel',e=>{{e.preventDefault();distance=Math.max(1.35,Math.min(15,distance+e.deltaY*.006));setCamera();}},{{passive:false}});
      scene.add(new THREE.HemisphereLight(0x9fdfff,0x06101a,2.1)); const key=new THREE.DirectionalLight(0xb5e6ff,2.6); key.position.set(5,3,4); scene.add(key);
      const stars=new THREE.BufferGeometry(); const sp=[]; for(let i=0;i<1100;i++){{const r=20+Math.random()*45, t=Math.random()*Math.PI*2, p=Math.acos(2*Math.random()-1);sp.push(r*Math.sin(p)*Math.cos(t),r*Math.cos(p),r*Math.sin(p)*Math.sin(t));}} stars.setAttribute('position',new THREE.Float32BufferAttribute(sp,3)); scene.add(new THREE.Points(stars,new THREE.PointsMaterial({{color:0x7098ac,size:.035,sizeAttenuation:true}})));
      if(data.showEarth){{const texture=new THREE.TextureLoader().load(window.parent.location.origin+'/app/static/earth-texture.png'); texture.colorSpace=THREE.SRGBColorSpace; const earth=new THREE.Mesh(new THREE.SphereGeometry(1,96,96),new THREE.MeshPhongMaterial({{map:texture,shininess:18,specular:0x406985}})); scene.add(earth); const atmosphere=new THREE.Mesh(new THREE.SphereGeometry(1.025,64,64),new THREE.MeshBasicMaterial({{color:0x4bbfff,transparent:true,opacity:.11,side:THREE.BackSide}})); scene.add(atmosphere);}}
      function line(points,color,width){{const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(points.flatMap(p=>[p[0]/scale,p[1]/scale,p[2]/scale]),3));return new THREE.Line(g,new THREE.LineBasicMaterial({{color,transparent:true,opacity:.92,linewidth:width}}));}}
      if(data.showOrbit)scene.add(line(data.orbit,0x55c7ff,2)); if(data.showGround)scene.add(line(data.ground,0x4f8194,1));
      let marker; if(data.showSatellite){{marker=new THREE.Group(); const bus=new THREE.Mesh(new THREE.BoxGeometry(.075,.065,.09),new THREE.MeshPhongMaterial({{color:0xd9e2e6,shininess:90}})); marker.add(bus); const nose=new THREE.Mesh(new THREE.CylinderGeometry(.035,.035,.035,12),new THREE.MeshPhongMaterial({{color:0x2a3944,shininess:80}})); nose.rotation.x=Math.PI/2;nose.position.z=.06;marker.add(nose); const panelMaterial=new THREE.MeshPhongMaterial({{color:0x174e8b,emissive:0x07182b,shininess:50}}); for(const side of [-1,1]){{const panel=new THREE.Mesh(new THREE.BoxGeometry(.18,.008,.06),panelMaterial);panel.position.x=side*.13;marker.add(panel);}} const antenna=new THREE.Mesh(new THREE.CylinderGeometry(.006,.006,.075,8),new THREE.MeshBasicMaterial({{color:0xffffff}}));antenna.position.y=.07;marker.add(antenna);scene.add(marker);}}
      const telemetry=document.getElementById('telemetry');
      const epochMs=data.times.map(x=>Date.parse(x)); let live=true, pausedAt=Date.now();
      function currentMs(){{return live?Date.now():pausedAt;}}
      function placeAt(ms){{if(!marker)return; let i=0; while(i<epochMs.length-1&&epochMs[i+1]<ms)i++; const j=Math.min(i+1,epochMs.length-1); const span=Math.max(1,epochMs[j]-epochMs[i]); const f=Math.max(0,Math.min(1,(ms-epochMs[i])/span)); const a=data.orbit[i],b=data.orbit[j]; marker.position.set((a[0]+(b[0]-a[0])*f)/scale,(a[1]+(b[1]-a[1])*f)/scale,(a[2]+(b[2]-a[2])*f)/scale); telemetry.textContent=`LIVE · ${{data.name}} · NORAD ${{data.norad}} · UTC ${{new Date(ms).toISOString().replace('T',' ').slice(0,19)}}`;}}
      placeAt(Date.now());
      document.getElementById('live').onclick=()=>live=true; document.getElementById('pause').onclick=()=>{{pausedAt=currentMs();live=false;}}; document.getElementById('reset').onclick=()=>{{yaw=.8;pitch=.45;distance=5;setCamera();}};
      function resize(){{const w=canvas.clientWidth,h=canvas.clientHeight;renderer.setSize(w,h,false);camera.aspect=w/h;camera.updateProjectionMatrix();}} function animate(t){{requestAnimationFrame(animate);resize(); placeAt(currentMs()); renderer.render(scene,camera);}} requestAnimationFrame(animate);
    </script>"""
    components.html(markup, height=650, scrolling=False)
