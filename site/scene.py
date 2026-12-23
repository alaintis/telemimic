"""Prepare the distributed G1 MJCF with the baseline simulation's implicit PD drives."""
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

site = Path(__file__).resolve().parent
robot = site.parent / "data/g1_description"
target = site / "dist/robot"
target.mkdir(parents=True, exist_ok=True)
drive_path = site.parent / "policies/g1/teleop-3pt/drive.json"
drive = json.loads(drive_path.read_text())
xml = ET.parse(robot / "g1_29dof.xml")
root = xml.getroot()
ET.SubElement(root, "option", timestep="0.005", integrator="implicitfast")
for geom in root.findall(".//worldbody//geom"):
    if geom.get("contype") != "0":
        geom.set("contype", "0")
        geom.set("conaffinity", "1")
ET.SubElement(root.find("worldbody"), "geom", name="floor", type="plane",
              size="0 0 0.05", friction="1 0.005 0.0001")
actuators = ET.SubElement(root, "actuator")
for i, name in enumerate(drive["joints"]):
    kp, kd, effort = (drive[key][i] for key in ("kp", "kd", "effort"))
    root.find(f".//joint[@name='{name}']").set("armature", str(drive["armature"][i]))
    ET.SubElement(actuators, "general", name=name, joint=name, gainprm=str(kp),
                  biastype="affine", biasprm=f"0 {-kp} {-kd}", forcerange=f"{-effort} {effort}")
files = []
for mesh in root.findall("./asset/mesh"):
    source = robot / mesh.attrib["file"]
    files.append(source.name)
    mesh.set("file", source.name)
    shutil.copyfile(source, target / source.name)
xml.write(target / "scene.xml", encoding="utf-8")
(target / "manifest.json").write_text(json.dumps(dict(meshes=files, **drive)))
