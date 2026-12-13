"""Convert the repo's Doggo URDF (../assets) into a floating-base MuJoCo robot model.

Writes everything to mujoco/generated/ (git-ignored): a copy of the URDF and meshes, the torso split
into one mesh per OBJ material (so the original colours survive), and generated/scene.xml.
build_scene.py then adds terrain, lights and the training-style foot collision on top of it."""
import shutil
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "assets"   # the repo robot model: doggo_v2.urdf + meshes/
GENERATED = HERE / "generated"


def add_torso_materials(asset, body, assets):
    """Split OBJ material groups into separate visual geoms; retain one collider."""
    materials = {}
    current = None
    for line in (assets / "meshes/base_link.mtl").read_text().splitlines():
        fields = line.split()
        if not fields or fields[0].startswith("#"):
            continue
        if fields[0] == "newmtl":
            current = materials.setdefault(fields[1], {})
        elif current is not None:
            current[fields[0]] = fields[1:]
    vertices, groups = [], {}
    name = "default"
    for line in (assets / "meshes/base_link.obj").read_text().splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "v":
            vertices.append(line)
        elif fields[0] == "usemtl":
            name = fields[1]
        elif fields[0] == "f":
            groups.setdefault(name, []).append([int(v.split("/")[0]) for v in fields[1:]])
    for geom in list(body.findall("geom")):
        if geom.get("contype") == "0":
            body.remove(geom)
    for name, faces in groups.items():
        used = sorted({index for face in faces for index in face})
        remap = {old: new for new, old in enumerate(used, 1)}
        lines = [vertices[index - 1] for index in used]
        lines.extend("f " + " ".join(str(remap[index]) for index in face) for face in faces)
        filename = f"torso_{name}.obj"
        (assets / "meshes" / filename).write_text("\n".join(lines) + "\n")
        material = materials[name]
        rgba = material.get("Kd", ["0.7"] * 3) + material.get("d", ["1"])
        ET.SubElement(asset, "material", name=name, rgba=" ".join(rgba),
                      specular=str(float(material.get("Ks", ["0.5"])[0])),
                      shininess=str(min(1., float(material.get("Ns", ["50"])[0]) / 1000)),
                      emission=str(min(0.3, max(map(float, material.get("Ke", ["0"]))))))
        ET.SubElement(asset, "mesh", name=f"torso_{name}", file=filename,
                      scale="0.001 0.001 0.001", inertia="shell")
        ET.SubElement(body, "geom", name=f"visual_{name}", type="mesh", mesh=f"torso_{name}",
                      material=name, contype="0", conaffinity="0", group="1", density="0")


def build():
    assets = GENERATED
    (assets / "meshes").mkdir(parents=True, exist_ok=True)
    shutil.copy(SOURCE / "doggo_v2.urdf", assets / "doggo_v2.urdf")
    for obj in (SOURCE / "meshes").iterdir():
        shutil.copy(obj, assets / "meshes" / obj.name)
    # MuJoCo's OBJ reader imports only the first object/group. The torso has 13
    # material groups: flatten them into one mesh, keeping all vertices/faces.
    source = assets / "meshes/base_link.obj"
    flattened = []
    for line in source.read_text().splitlines():
        if line.startswith("v "):
            flattened.append(line)
        elif line.startswith("f "):
            flattened.append("f " + " ".join(v.split("/")[0] for v in line.split()[1:]))
    (assets / "meshes/base_link_mujoco.obj").write_text("\n".join(flattened) + "\n")
    root = ET.parse(assets / "doggo_v2.urdf").getroot()
    for mesh in root.iter("mesh"):
        name = Path(mesh.get("filename")).name
        mesh.set("filename", "base_link_mujoco.obj" if name == "base_link.obj" else name)
    extension = ET.SubElement(root, "mujoco")
    ET.SubElement(extension, "compiler", meshdir=str(assets / "meshes"),
                  discardvisual="false", fusestatic="false", balanceinertia="false")
    # URDF roots are fixed by default. An explicit floating joint preserves body inertia.
    ET.SubElement(root, "link", name="world")
    floating = ET.SubElement(root, "joint", name="floating_base", type="floating")
    ET.SubElement(floating, "parent", link="world")
    ET.SubElement(floating, "child", link="body")
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    intermediate = assets / "converted.xml"
    mujoco.mj_saveLastXML(str(intermediate), model)
    scene = ET.parse(intermediate).getroot()
    scene.find("compiler").set("meshdir", "meshes")
    ET.SubElement(scene, "option", timestep="0.002", gravity="0 0 -9.81",
                  integrator="implicitfast", iterations="100")
    visual_settings = ET.SubElement(scene, "visual")
    ET.SubElement(visual_settings, "global", offwidth="1280", offheight="720", fovy="35")
    ET.SubElement(visual_settings, "quality", shadowsize="4096", offsamples="4")
    ET.SubElement(visual_settings, "headlight", ambient="0.25 0.25 0.27",
                  diffuse="0.35 0.35 0.35", specular="0.15 0.15 0.15")
    ET.SubElement(visual_settings, "map", fogstart="8", fogend="25", zfar="40")
    ET.SubElement(visual_settings, "rgba", haze="0.82 0.86 0.91 1")
    asset = scene.find("asset")
    ET.SubElement(asset, "texture", name="studio_sky", type="skybox", builtin="gradient",
                  rgb1="0.72 0.79 0.88", rgb2="0.94 0.96 0.98", width="512", height="3072")
    ET.SubElement(asset, "texture", name="checker", type="2d", builtin="checker",
                  rgb1="0.40 0.42 0.45", rgb2="0.44 0.46 0.49", width="512", height="512")
    ET.SubElement(asset, "material", name="floor", texture="checker", texrepeat="1 1",
                  texuniform="true", reflectance="0", shininess="0.1", specular="0.1")
    world = scene.find("worldbody")
    ET.SubElement(world, "light", name="key", pos="-2 -3 4", dir="0.4 0.6 -1",
                  mode="trackcom", directional="false", cutoff="60", exponent="1",
                  diffuse="0.65 0.61 0.55", specular="0.35 0.35 0.35", castshadow="true")
    ET.SubElement(world, "light", name="fill", pos="3 -1 3", dir="-1 0 -1",
                  directional="true", diffuse="0.30 0.35 0.43", specular="0.15 0.18 0.22",
                  castshadow="false")
    ET.SubElement(world, "light", name="rim", pos="1 4 4", dir="0 -1 -1",
                  directional="true", diffuse="0.40 0.43 0.48", specular="0.3 0.3 0.3",
                  castshadow="false")
    ET.SubElement(world, "geom", name="ground", type="plane", size="0 0 0.1",
                  material="floor", contype="1", conaffinity="2", friction="0.6 0.005 0.0001")
    body = world.find("body[@name='body']")
    body.set("pos", "0 0 0.65")
    for geom in body.iter("geom"):
        visual = geom.get("contype") == "0" and geom.get("conaffinity") == "0"
        if not visual:
            # Match training: robot-ground collisions, no robot self collisions.
            geom.set("contype", "2")
            geom.set("conaffinity", "1")
            geom.set("friction", "0.6 0.005 0.0001")
        if geom.get("type") == "mesh":
            # The USD leg material is ABS_Hard_Leather_Grey (remote MDL).
            # Approximate it with gray here; suppress duplicate collision rendering.
            geom.set("rgba", "0.25 0.26 0.27 1" if visual else "0.25 0.26 0.27 0")
            if not visual:
                geom.set("group", "3")
        else:
            geom.set("rgba", "0.15 0.15 0.17 1")
    add_torso_materials(asset, body, assets)
    actuator = ET.SubElement(scene, "actuator")
    for joint in body.iter("joint"):
        if joint.get("type") != "free":
            # The trained explicit PD actuator overrides the URDF knee's 95.5 Nm limit.
            joint.set("actuatorfrcrange", "-100 100")
            ET.SubElement(actuator, "motor", name=joint.get("name"), joint=joint.get("name"),
                          ctrllimited="true", ctrlrange="-100 100")
    ET.indent(scene)
    output = assets / "scene.xml"
    ET.ElementTree(scene).write(output, encoding="unicode")
    compiled = mujoco.MjModel.from_xml_path(str(output))
    assert (compiled.nq, compiled.nv, compiled.nu) == (19, 18, 12)
    print(f"Built {output}: {compiled.nbody} bodies, {compiled.nu} actuators, mass={compiled.body_mass.sum():.3f} kg")
    return output


if __name__ == "__main__":
    build()
