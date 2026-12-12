import bpy, sys, json, math
from pathlib import Path
from mathutils import Vector

argv=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else sys.argv[1:]
manifest=Path(argv[argv.index('--manifest')+1]).resolve(); m=json.loads(manifest.read_text())
out=Path(argv[argv.index('--output')+1]).resolve(); out.parent.mkdir(parents=True,exist_ok=True)
scene=bpy.context.scene; scene.render.engine='BLENDER_WORKBENCH'; scene.render.resolution_x=640; scene.render.resolution_y=480; scene.render.resolution_percentage=100
scene.display.shading.light='STUDIO'; scene.display.shading.studio_light='paint.sl'; scene.display.shading.color_type='MATERIAL'; scene.display.shading.show_shadows=True; scene.display.shading.show_cavity=True
objs=[o for o in bpy.context.scene.objects if o.type=='MESH']
for i,o in enumerate(objs):
    mat=bpy.data.materials.get('mat_'+o.name) or bpy.data.materials.new('mat_'+o.name)
    mat.diffuse_color=[(0.06,0.18,0.65,1),(0.88,0.58,0.08,1),(0.55,0.72,0.12,1)][i%3]
    o.data.materials.clear(); o.data.materials.append(mat)
    o.select_set(False)
lo=Vector((1e9,1e9,1e9)); hi=Vector((-1e9,-1e9,-1e9))
for o in objs:
    for v in o.data.vertices:
        p=o.matrix_world@v.co; lo.x=min(lo.x,p.x);lo.y=min(lo.y,p.y);lo.z=min(lo.z,p.z);hi.x=max(hi.x,p.x);hi.y=max(hi.y,p.y);hi.z=max(hi.z,p.z)
c=(lo+hi)/2; size=max(hi.x-lo.x,hi.y-lo.y,hi.z-lo.z); cam=bpy.data.cameras.new('Camera'); co=bpy.data.objects.new('Camera',cam);scene.collection.objects.link(co);scene.camera=co
# Default HAT/SAM3D camera convention: world coordinates are already camera
# coordinates (x right, y down, z forward).  Use the same pinhole FOV.
co.location=(0,0,0); co.rotation_euler=(math.pi,0,0); cam.type='PERSP'; cam.lens=50
f=float(m.get('image',{}).get('focal',640/(2*math.tan(math.radians(float(m.get('image',{}).get('fov_deg',49.1)))/2))))
cam.sensor_width=cam.lens*scene.render.resolution_x/f
scene.render.filepath=str(out);bpy.ops.render.render(write_still=True);print(json.dumps({'output':str(out),'objects':[o.name for o in objs]}))
