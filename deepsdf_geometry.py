"""Offline DeepSDF auto-decoder experiment. All mesh, SDF, point and transform inputs use millimetres.

Training manifest: {canonical_scale_mm, frame_convention, specimens:[...]}. Every specimen names a
unique fruit_id, batch_id, source_kind (measured/public/synthetic), and split (development/holdout).
Development specimens also name a source, closed_mesh (triangular OBJ or geometry_benchmark JSON),
signed_samples (NPZ), and frame. The signed NPZ keys are xyz_mm[N,3], sdf_mm[N], mesh_sha256 (string)
and convention="negative_inside_mm". Distances must be computed independently from the same closed
mesh. Only development specimens expose signed-distance samples to training.

Fit query: {fruit_id,batch_id,source_kind,points_file,source,frame,frame_convention,
frame_basis:"visible_landmarks" or "external_fixture",surface:"visible_only"}. points_file is a
non-pickled NPZ with points_mm[N,3] (e.g. the MoGe visible point export); identifiers must be on
the predeclared holdout list. A frame has origin_mm[3] and rotation_camera_to_canonical[3,3].
Source must explain how the frame was obtained without access to hidden held-out geometry.

Output cube is centred on that canonical origin with axes spanning +/- canonical_scale_mm.
Exported zero surfaces and all occluded areas are model estimates. mesh validation before volume
measurement is available separately with geometry_benchmark.py.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from geometry_benchmark import read_mesh


SOURCE = "https://openaccess.thecvf.com/content_CVPR_2019/html/Park_DeepSDF_Learning_Continuous_Signed_Distance_Functions_for_Shape_Representation_CVPR_2019_paper.html"


def digest(path):
    with Path(path).open("rb") as f:
        h = hashlib.sha256()
        for part in iter(lambda: f.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _write(path, payload):
    with path.open("x", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)


class Decoder(nn.Module):
    """Shape code and query XYZ -> signed distance. Reinject the input halfway through the MLP."""
    def __init__(self, latent=64, width=256):
        super().__init__()
        if not 1 <= latent < width - 3:
            raise ValueError("隐藏层宽度须大于潜码维数加三")
        dims = [latent + 3] + [width] * 8 + [1]
        self.layers = nn.ModuleList(nn.Linear(dims[i], dims[i+1] - (dims[0] if i == 3 else 0))
                                    for i in range(len(dims) - 1))
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, code, xyz):
        inputs = torch.cat((code.expand(len(xyz), -1), xyz), dim=1)
        x = inputs
        for i, layer in enumerate(self.layers):
            if i == 4:
                x = torch.cat((x, inputs), dim=1)
            x = layer(x)
            x = torch.relu(x) if i < len(self.layers) - 1 else torch.tanh(x)
        return x[:, 0]


def _pose(frame):
    rot = np.asarray(frame["rotation_camera_to_canonical"], dtype=float)
    origin = np.asarray(frame["origin_mm"], dtype=float)
    if (origin.shape != (3,) or not np.isfinite(origin).all() or rot.shape != (3,3)
            or not np.allclose(rot @ rot.T, np.eye(3), atol=1e-5)
            or not math.isclose(np.linalg.det(rot), 1, abs_tol=1e-5)):
        raise ValueError("坐标系须有有限毫米原点和右手正交旋转")
    return origin, rot


def _canonical(xyz, frame, scale):
    xyz = np.asarray(xyz, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not xyz.size or not np.isfinite(xyz).all():
        raise ValueError("三维点必须为有限的 N×3 数组")
    origin, rot = _pose(frame)
    return torch.tensor((xyz-origin) @ rot.T / scale, dtype=torch.float32)


def _split(spec):
    specimens = spec["specimens"]
    ids = [r["fruit_id"] for r in specimens]
    if len(set(ids)) != len(ids) or any(not isinstance(v,str) or not v.strip() for v in ids):
        raise ValueError("需不同的实物编号，每颗果实只列一次")
    if not spec.get("frame_convention") or not all(r.get("batch_id") for r in specimens):
        raise ValueError("需注明实物批次及统一物体坐标约定")
    dev = [r for r in specimens if r["split"] == "development"]
    hold = [r for r in specimens if r["split"] == "holdout"]
    if len(dev) < 2 or not hold or len(hold)+len(dev) != len(specimens):
        raise ValueError("至少需要两个不同开发实物和预留的独立实物")
    if {r["batch_id"] for r in dev} & {r["batch_id"] for r in hold}:
        raise ValueError("开发与留出批次重叠")
    kinds = {r["source_kind"] for r in specimens}
    if not kinds <= {"public","measured","synthetic"} or ("synthetic" in kinds and len(kinds)>1):
        raise ValueError("实测与合成证据需隔离")
    return dev, hold, kinds


def train(manifest, checkpoint, steps=1000, samples=512, latent=64, width=256, seed=42):
    manifest, checkpoint = Path(manifest), Path(checkpoint)
    spec = _read(manifest)
    dev, held, kinds = _split(spec)
    scale = float(spec["canonical_scale_mm"])
    if not math.isfinite(scale) or scale <= 0 or steps < len(dev) or samples < 2:
        raise ValueError("需要有效空间尺度、训练步数及采样数")
    tables, used_meshes, records = [], set(), []
    for row in dev:
        mesh_path, sdf_path = [manifest.parent / row[k] for k in ("closed_mesh","signed_samples")]
        mesh = read_mesh(mesh_path, "mm")
        if mesh["sha256"] in used_meshes:
            raise ValueError("同一开发网格不能重复计为独立果实")
        used_meshes.add(mesh["sha256"])
        with np.load(sdf_path, allow_pickle=False) as data:
            if (str(data["mesh_sha256"].item()) != mesh["sha256"]
                    or str(data["convention"].item()) != "negative_inside_mm"):
                raise ValueError("SDF 采样包须绑定对应闭合网格哈希并注明内部负号和毫米单位")
            xyz = _canonical(data["xyz_mm"],row["frame"],scale)
            values = np.asarray(data["sdf_mm"],dtype=np.float32)
        if (values.shape != (len(xyz),) or not np.isfinite(values).all() or
                not (values.min() < 0 < values.max()) or not row.get("source")):
            raise ValueError("开发实物须有来源及与点一一对应的内外有符号距离")
        sdf = torch.from_numpy(values / scale)
        tables.append((xyz, sdf, torch.where(sdf < 0)[0], torch.where(sdf >= 0)[0]))
        records.append({"fruit_id":row["fruit_id"],"batch_id":row["batch_id"],"source":row["source"],
                        "mesh_sha256":mesh["sha256"],"samples_sha256":digest(sdf_path),"n":len(xyz)})
    torch.manual_seed(seed)
    decoder = Decoder(latent,width)
    codes = nn.Embedding(len(dev),latent)
    nn.init.normal_(codes.weight,std=0.01)
    optimizer = torch.optim.Adam([{"params":decoder.parameters(),"lr":5e-4},{"params":codes.parameters(),"lr":1e-3}])
    # Truncated SDF likelihood plus a zero-centred Gaussian shape-code prior.
    clamp = 0.1
    for iteration in range(steps):
        if iteration % len(dev) == 0:
            order = torch.randperm(len(dev))
        i = int(order[iteration % len(dev)])
        xyz, sdf, inside, outside = tables[i]
        idx = torch.cat([g[torch.randint(len(g),(n,))] for g,n in
                         ((inside,samples//2),(outside,samples-samples//2))])
        code = codes.weight[i]
        pred = decoder(code,xyz[idx])
        loss = (pred.clamp(-clamp,clamp)-sdf[idx].clamp(-clamp,clamp)).abs().mean() + 1e-4 * code.square().sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    info = {"schema":1,"kind":"DeepSDF auto-decoder","paper":SOURCE,"latent":latent,"width":width,
            "canonical_scale_mm":scale,"frame_convention":spec["frame_convention"],"steps":steps,"samples":samples,
            "seed":seed,"truncation_normalized":clamp,"source_kinds":sorted(kinds),
            "manifest_sha256":digest(manifest),"development":records,
            "holdout":[{k:r[k] for k in ("fruit_id","batch_id","source_kind")} for r in held],
            "market_validated":False}
    with checkpoint.open("xb") as f:
        torch.save({"info":info,"decoder":decoder.state_dict()},f)
    return info


def fit(checkpoint, query_path, out, steps=300, samples=512, grid_size=32, seed=17):
    checkpoint,query_path,out = map(Path,(checkpoint,query_path,out))
    if steps <= 0 or samples <= 0 or not 8 <= grid_size <= 128:
        raise ValueError("拟合步数、采样量或等值网格大小无效")
    saved = torch.load(checkpoint,map_location="cpu",weights_only=True)
    info, q = saved["info"], _read(query_path)
    identity = {k:q[k] for k in ("fruit_id","batch_id","source_kind")}
    if identity not in info["holdout"]:
        raise ValueError("只可拟合已声明的留出实物及其批次和来源")
    if (q.get("frame_convention") != info["frame_convention"] or
            q.get("frame_basis") not in ("visible_landmarks","external_fixture")
            or q.get("surface") != "visible_only" or not q.get("source")):
        raise ValueError("需要可追溯的可见点及由可见标志/独立夹具确定的统一物体坐标系")
    visible_path = query_path.parent / q["points_file"]
    if digest(visible_path) in {r["samples_sha256"] for r in info["development"]}:
        raise ValueError("测试点文件复用了训练样本")
    with np.load(visible_path,allow_pickle=False) as data:
        xyz = _canonical(data["points_mm"],q["frame"],info["canonical_scale_mm"])
    if len(xyz) < 4:
        raise ValueError("可见表面点不足")
    decoder = Decoder(info["latent"],info["width"])
    decoder.load_state_dict(saved["decoder"])
    decoder.eval().requires_grad_(False)
    torch.manual_seed(seed)
    code = torch.zeros(info["latent"],requires_grad=True)
    optimizer = torch.optim.Adam([code],lr=0.005)
    for _ in range(steps):
        selected = xyz[torch.randint(len(xyz),(min(samples,len(xyz)),))]
        loss = decoder(code,selected).abs().mean() + 1e-4 * code.square().sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        res = torch.cat([decoder(code,pts).abs() for pts in xyz.split(8192)])
        axis = torch.linspace(-1,1,grid_size)
        grid = torch.stack(torch.meshgrid(axis,axis,axis,indexing="ij"),dim=-1).reshape(-1,3)
        values = torch.cat([decoder(code,pts) for pts in grid.split(8192)]).reshape((grid_size,)*3)
        field_mm = values.numpy()*info["canonical_scale_mm"]
    unchanged = all(torch.equal(v,saved["decoder"][k]) for k,v in decoder.state_dict().items())
    if not unchanged:
        raise RuntimeError("拟合阶段改变了解码器")
    report = dict(identity,method="DeepSDF latent-only visible-surface fitting",checkpoint_sha256=digest(checkpoint),
                  decoder_unchanged=unchanged,source=q["source"],frame_basis=q["frame_basis"],
                  visible_file_sha256=digest(visible_path),query_sha256=digest(query_path),
                  visible_count=len(xyz),visible_mean_abs_predicted_sdf_mm=float(res.mean())*info["canonical_scale_mm"],
                  grid_has_zero_crossing=bool(field_mm.min()<0<field_mm.max()),grid_size=grid_size,
                  grid_axis_order="xyz",isovalue_mm=0,seed=seed,steps=steps,latent=code.detach().tolist(),
                  hidden_surface_validated=False,market_validated=False)
    out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(out/"predicted_field.npz",sdf_mm=field_mm,axis_mm=axis.numpy()*info["canonical_scale_mm"])
    _write(out/"result.json",report)
    return report


def export_iso(field_path, destination):
    """Optional marching cubes export in the known canonical millimetre coordinate system."""
    try:
        from skimage.measure import marching_cubes
    except ImportError as e:
        raise ValueError("零等值面导出需要可选的 scikit-image；采样的 SDF 场独立保留") from e
    with np.load(field_path,allow_pickle=False) as data:
        field,axis = data["sdf_mm"],data["axis_mm"]
    if not field.min() < 0 < field.max():
        raise ValueError("场内无零交叉，不能导出表面")
    boundary = [np.take(field,[0,-1],axis=k) for k in range(3)]
    if any(np.min(face) <= 0 for face in boundary):
        raise ValueError("等值面接触体素网格边界，无法声称闭合")
    step = float(axis[1]-axis[0])
    verts, faces, _, _ = marching_cubes(field,level=0,spacing=(step,)*3,allow_degenerate=False)
    verts += float(axis[0])
    oriented = np.sum(np.einsum("ij,ij->i",verts[faces[:,0]],np.cross(verts[faces[:,1]],verts[faces[:,2]])))
    if oriented < 0:
        faces = faces[:,::-1]
    with Path(destination).open("x",encoding="ascii") as f:
        f.write("# DeepSDF inferred zero surface, canonical mm; unobserved regions are predicted\n")
        for v in verts:
            f.write("v {:.8g} {:.8g} {:.8g}\n".format(*v))
        for face in faces:
            f.write("f {} {} {}\n".format(*(face+1)))


def main():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = p.add_subparsers(dest="action",required=True)
    a=commands.add_parser("train")
    a.add_argument("manifest")
    a.add_argument("checkpoint")
    a.add_argument("--steps",type=int,default=1000)
    b=commands.add_parser("fit")
    b.add_argument("checkpoint")
    b.add_argument("query")
    b.add_argument("out")
    b.add_argument("--steps",type=int,default=300)
    b.add_argument("--grid",type=int,default=32)
    c=commands.add_parser("iso")
    c.add_argument("field")
    c.add_argument("out")
    args=p.parse_args()
    torch.set_num_threads(min(4,torch.get_num_threads()))
    try:
        if args.action=="train":
            train(args.manifest,args.checkpoint,steps=args.steps)
        elif args.action=="fit":
            fit(args.checkpoint,args.query,args.out,steps=args.steps,grid_size=args.grid)
        else:
            export_iso(args.field,args.out)
    except (KeyError,ValueError,OSError) as error:
        p.exit(2,str(error)+"\n")


if __name__=="__main__":
    main()
