"""stereo_pds — pipeline stéréo Navcam MSL : lecture PDS3, CAHVOR, rectification, SGBM/RAFT-Stereo,
filtres de confiance, changement de repère et validation contre les produits XYZ de la NASA."""
import re, time
from pathlib import Path
import numpy as np, cv2

# =====================================================================================
# 1. Lecture PDS3
# =====================================================================================
def _vec(s):
    s = re.sub(r"<[^>]*>", "", s)
    return np.array([float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s)])

def label_value(txt, key):
    m = re.search(rf"^\s*{key}\s*=\s*(.+)$", txt, re.M)
    return m.group(1).strip().strip('"') if m else None

def parse_camera_model(txt):
    m = re.search(r"GROUP\s*=\s*(GEOMETRIC_CAMERA_MODEL\w*)(.*?)END_GROUP\s*=\s*\1", txt, re.S)
    if not m:
        return None
    g = m.group(2); out = {"group": m.group(1)}
    t = re.search(r"MODEL_TYPE\s*=\s*\"?(\w+)", g); out["type"] = t.group(1) if t else None
    ids = re.search(r"MODEL_COMPONENT_ID\s*=\s*\(([^)]*)\)", g)
    names = [x.strip().strip('"') for x in ids.group(1).split(",")] if ids else list("CAHVOR")
    for i, n in enumerate(names, 1):
        mc = re.search(rf"MODEL_COMPONENT_{i}\s*=\s*\(([^)]*)\)", g, re.S)
        if mc: out[n.upper()] = _vec(mc.group(1))
    f = re.search(r"REFERENCE_COORD_SYSTEM_NAME\s*=\s*\"?(\w+)", g); out["frame"] = f.group(1) if f else None
    fi = re.search(r"REFERENCE_COORD_SYSTEM_INDEX\s*=\s*\(([^)]*)\)", g)
    out["frame_index"] = fi.group(1).replace(" ", "") if fi else None
    return out

def parse_coord_systems(txt):
    # Tous les groupes *_COORDINATE_SYSTEM / *_FRAME décrivant un repère par rapport à un autre
    out = []
    for m in re.finditer(r"GROUP\s*=\s*(\w*COORD\w*)(.*?)END_GROUP\s*=\s*\1", txt, re.S):
        g = m.group(2)
        off = re.search(r"ORIGIN_OFFSET_VECTOR\s*=\s*\(([^)]*)\)", g)
        q = re.search(r"ORIGIN_ROTATION_QUATERNION\s*=\s*\(([^)]*)\)", g)
        name = re.search(r"COORDINATE_SYSTEM_NAME\s*=\s*\"?(\w+)", g)
        ref = re.search(r"REFERENCE_COORD_SYSTEM_NAME\s*=\s*\"?(\w+)", g)
        out.append(dict(group=m.group(1), name=name.group(1) if name else None, ref=ref.group(1) if ref else None,
                        offset=_vec(off.group(1)) if off else None, quat=_vec(q.group(1)) if q else None))
    return out

def read_pds_image(lbl_path):
    txt = Path(lbl_path).read_text(errors="ignore")
    try:
        import pdr
        d = pdr.read(str(lbl_path))
        keys = [k for k in d.keys() if str(k).upper().endswith("IMAGE")]
        if keys:
            return np.squeeze(np.asarray(d[keys[0]])).astype(np.float32), txt
    except Exception:
        pass
    obj = re.search(r"OBJECT\s*=\s*IMAGE\b(.*?)END_OBJECT\s*=\s*IMAGE", txt, re.S).group(1)
    g = lambda k, d=None: (re.search(rf"\b{k}\s*=\s*\"?([\w.]+)", obj) or [None, d])[1]
    lines, samples, bands = int(g("LINES")), int(g("LINE_SAMPLES")), int(g("BANDS", 1))
    bits, stype = int(g("SAMPLE_BITS")), g("SAMPLE_TYPE")
    ptr = re.search(r"\^IMAGE\s*=\s*\(\s*\"([^\"]+)\"\s*,\s*(\d+)\s*(<BYTES>)?\s*\)", txt)
    rb = int(re.search(r"RECORD_BYTES\s*=\s*(\d+)", txt).group(1))
    off = int(ptr.group(2)) if ptr.group(3) else (int(ptr.group(2)) - 1) * rb
    fn = Path(lbl_path).with_name(ptr.group(1)); fn = fn if fn.exists() else Path(lbl_path).with_suffix(".IMG")
    kind = "f" if "REAL" in stype else ("u" if "UNSIGNED" in stype else "i")
    end = "<" if ("LSB" in stype or "PC_" in stype or "VAX" in stype) else ">"
    a = np.fromfile(fn, dtype=f"{end}{kind}{bits // 8}", offset=off, count=lines * samples * bands)
    return np.squeeze(a.reshape(bands, lines, samples)).astype(np.float32), txt

# =====================================================================================
# 2. CAHVOR et rectification
# =====================================================================================
def cahvor_project(P, cam):
    C, A, H, V = cam["C"], cam["A"], cam["H"], cam["V"]
    p = P - C
    if "O" in cam and "R" in cam and len(cam["R"]) == 3:
        O, R = cam["O"], cam["R"]
        zeta = p @ O; lam = p - zeta[:, None] * O
        tau = np.sum(lam ** 2, 1) / zeta ** 2
        p = p + (R[0] + R[1] * tau + R[2] * tau ** 2)[:, None] * lam
    d = p @ A
    return np.stack([(p @ H) / d, (p @ V) / d], 1)

def cahv_intrinsics(cam):
    A, H, V = cam["A"], cam["H"], cam["V"]
    return np.linalg.norm(np.cross(A, H)), np.linalg.norm(np.cross(A, V)), A @ H, A @ V

def stereo_rectify(camL, camR, size=(1024, 1024), f=None):
    W, Hh = size
    b = camR["C"] - camL["C"]; B = np.linalg.norm(b); x = b / B
    z = (camL["A"] + camR["A"]) / 2; z = z - (z @ x) * x; z /= np.linalg.norm(z)
    y = np.cross(z, x); Rr = np.stack([x, y, z])
    f = f or float(np.mean([cahv_intrinsics(camL)[0], cahv_intrinsics(camR)[0]]))
    cx, cy = W / 2, Hh / 2
    u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(Hh, dtype=np.float64))
    rays = np.stack([(u - cx) / f, (v - cy) / f, np.ones_like(u)], -1).reshape(-1, 3) @ Rr
    maps = []
    for cam in (camL, camR):
        q = cahvor_project(cam["C"] + rays, cam).reshape(Hh, W, 2).astype(np.float32)
        maps.append((q[..., 0], q[..., 1]))
    return dict(maps=maps, R=Rr, f=f, cx=cx, cy=cy, B=B, size=size, camL=camL, camR=camR)

def rect_project(P, rect, cam_C):
    X = (P - cam_C) @ rect["R"].T
    return np.stack([rect["f"] * X[:, 0] / X[:, 2] + rect["cx"], rect["f"] * X[:, 1] / X[:, 2] + rect["cy"]], 1), X[:, 2]

def warp_mask(mask_raw, rect, side=0):
    # masque dans la géométrie brute (EDR / AI4Mars) -> géométrie rectifiée
    mx, my = rect["maps"][side]
    return cv2.remap(mask_raw.astype(np.uint8), mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=255)

def inside_raw(rect, side=0):
    mx, my = rect["maps"][side]; W, H = rect["size"]
    return (mx >= 0) & (mx <= W - 1) & (my >= 0) & (my <= H - 1)

def norm8(a):
    lo, hi = np.percentile(a, [0.5, 99.5])
    return np.clip((a - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)

def disparity_to_points(disp, rect):
    f, cx, cy, B = rect["f"], rect["cx"], rect["cy"], rect["B"]
    H, W = disp.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    ok = disp > 0
    Z = np.where(ok, f * B / np.where(ok, disp, 1), np.nan)
    Xr = np.stack([(u - cx) * Z / f, (v - cy) * Z / f, Z], -1)
    return Xr @ rect["R"] + rect["camL"]["C"], ok

# =====================================================================================
# 3. Appariement : SGBM (référence) et RAFT-Stereo
# =====================================================================================
SGBM_PARAMS = dict(minDisparity=0, numDisparities=256, blockSize=5, P1=8 * 25, P2=32 * 25, disp12MaxDiff=-1,
                   uniquenessRatio=10, speckleWindowSize=100, speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)

def sgbm(rl, rr, **kw):
    # Les numDisparities premières colonnes sont normalement perdues : on élargit l'image à gauche puis on recadre.
    p = {**SGBM_PARAMS, **kw}; pad = p["numDisparities"]
    m = cv2.StereoSGBM_create(**p)
    L = cv2.copyMakeBorder(rl, 0, 0, pad, 0, cv2.BORDER_CONSTANT, value=0)
    R = cv2.copyMakeBorder(rr, 0, 0, pad, 0, cv2.BORDER_CONSTANT, value=0)
    return m.compute(L, R)[:, pad:].astype(np.float32) / 16

def sgbm_lr(rl, rr):
    dL = sgbm(rl, rr)
    dR = np.fliplr(sgbm(np.ascontiguousarray(np.fliplr(rr)), np.ascontiguousarray(np.fliplr(rl))))
    return dL, dR

class RaftStereo:
    """Enveloppe minimale autour du code officiel princeton-vl/RAFT-Stereo (disparité = -flow_up)."""
    def __init__(self, repo, ckpt, iters=32, mixed=True, corr="reg", device="cuda"):
        import sys, argparse, torch
        sys.path[:0] = [str(repo), str(Path(repo) / "core")]
        from core.raft_stereo import RAFTStereo
        from core.utils.utils import InputPadder
        self.torch, self.Padder, self.iters, self.device = torch, InputPadder, iters, device
        args = argparse.Namespace(hidden_dims=[128] * 3, corr_implementation=corr, shared_backbone=False, corr_levels=4,
                                  corr_radius=4, n_downsample=2, context_norm="batch", slow_fast_gru=False,
                                  n_gru_layers=3, mixed_precision=mixed and device == "cuda")
        model = RAFTStereo(args)
        sd = torch.load(ckpt, map_location=device)
        # équivalent au chargement officiel (DataParallel puis .module) : on retire le préfixe "module."
        model.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in sd.items()})
        self.model = model.to(device).eval()

    def __call__(self, rl, rr):
        t = self.torch
        to = lambda a: t.from_numpy(np.repeat(a[..., None], 3, -1)).permute(2, 0, 1).float()[None].to(self.device)
        i1, i2 = to(rl), to(rr)
        pad = self.Padder(i1.shape, divis_by=32); i1, i2 = pad.pad(i1, i2)
        with t.no_grad():
            _, flow = self.model(i1, i2, iters=self.iters, test_mode=True)
        return (-pad.unpad(flow).squeeze()).float().cpu().numpy()

    def lr(self, rl, rr):
        dL = self(rl, rr)
        dR = np.fliplr(self(np.ascontiguousarray(np.fliplr(rr)), np.ascontiguousarray(np.fliplr(rl))))
        return dL, dR

# =====================================================================================
# 4. Filtres
# =====================================================================================
def lr_consistency(dL, dR, tol=1.0):
    H, W = dL.shape
    u = np.arange(W)[None, :].repeat(H, 0)
    ur = np.round(u - dL).astype(int); ok = (ur >= 0) & (ur < W) & (dL > 0)
    dRm = np.zeros_like(dL); rows = np.arange(H)[:, None].repeat(W, 1)
    dRm[ok] = dR[rows[ok], ur[ok]]
    return ok & (np.abs(dL - dRm) <= tol)

def texture_mask(img8, win=7, min_std=3.0):
    f = img8.astype(np.float32)
    m = cv2.blur(f, (win, win)); s = np.sqrt(np.maximum(cv2.blur(f * f, (win, win)) - m * m, 0))
    return s >= min_std

def local_consistency(d, ksize=5, tol=1.0):
    med = cv2.medianBlur(np.where(d > 0, d, 0).astype(np.float32), ksize)
    return np.abs(d - med) <= tol

FILTER_ORDER = ["brut", "invalides", "rover", "30m", "gauche-droite", "texture", "coherence_locale"]

def build_filters(dL, dR, rl, rect, rover_raw=None, range_raw=None, max_range=30.0,
                  lr_tol=1.0, min_std=3.0, loc_tol=1.0):
    """Renvoie la liste cumulée (nom, masque) des filtres, dans l'ordre FILTER_ORDER."""
    d30 = rect["f"] * rect["B"] / max_range
    steps = [("brut", dL > 0)]
    steps.append(("invalides", steps[-1][1] & np.isfinite(dL) & (dL >= 1) & (dL < 255) & (rl > 0) & inside_raw(rect, 0)))
    m = steps[-1][1].copy()
    if rover_raw is not None: m &= warp_mask(rover_raw > 0, rect) == 0
    steps.append(("rover", m))
    m = steps[-1][1] & (dL >= d30)
    if range_raw is not None: m &= warp_mask(range_raw > 0, rect) == 0
    steps.append(("30m", m))
    steps.append(("gauche-droite", steps[-1][1] & lr_consistency(dL, dR, lr_tol)))
    steps.append(("texture", steps[-1][1] & texture_mask(rl, min_std=min_std)))
    steps.append(("coherence_locale", steps[-1][1] & local_consistency(dL, tol=loc_tol)))
    return steps

# =====================================================================================
# 5. Repères et vérité terrain NASA
# =====================================================================================
def quat_to_R(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])

def frame_hypotheses(labels):
    """Transformations candidates  repère NASA (XYZ) -> repère du modèle caméra (rover).
    Construites à partir des groupes ROVER_COORDINATE_SYSTEM des étiquettes (offset + quaternion)."""
    hyps = {"identite": (np.eye(3), np.zeros(3))}
    for txt in labels:
        for cs in parse_coord_systems(txt):
            if cs["offset"] is None or cs["quat"] is None or len(cs["quat"]) != 4: continue
            R, o = quat_to_R(cs["quat"]), cs["offset"]
            tag = f"{cs['name'] or cs['group']}->{cs['ref'] or '?'}"
            # X_ref = R·X_frame + o  =>  X_frame = Rᵀ(X_ref - o)   (convention inverse testée aussi)
            hyps.setdefault(f"{tag} (q direct)", (R.T, -R.T @ o))
            hyps.setdefault(f"{tag} (q inverse)", (R, -R @ o))
    return hyps

def nasa_points(xyz, valid_min=1e-6):
    if xyz.ndim == 3 and xyz.shape[0] == 3: xyz = np.moveaxis(xyz, 0, -1)
    ok = np.all(np.isfinite(xyz), -1) & (np.abs(xyz).sum(-1) > valid_min)
    return xyz, ok

def choose_frame(xyz, ok, camL, hyps, n=20000, seed=0):
    """Choisit la transformation qui rend les points NASA cohérents avec le CAHVOR gauche :
    chaque point XYZ stocké au pixel (u,v) doit se reprojeter en (u,v)."""
    v, u = np.nonzero(ok); rng = np.random.default_rng(seed)
    s = rng.choice(len(u), min(n, len(u)), replace=False)
    P = xyz[v[s], u[s]]
    res = {}
    for name, (R, t) in hyps.items():
        q = cahvor_project(P @ R.T + t, camL)
        res[name] = float(np.nanmedian(np.hypot(q[:, 0] - u[s], q[:, 1] - v[s])))
    best = min(res, key=res.get)
    return best, res

def umeyama(X, Y, with_scale):
    mx, my = X.mean(0), Y.mean(0); Xc, Yc = X - mx, Y - my
    U, Sg, Vt = np.linalg.svd(Yc.T @ Xc / len(X))
    D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt)); R = U @ D @ Vt
    s = (Sg * np.diag(D)).sum() / Xc.var(0).sum() if with_scale else 1.0
    return s, R, my - s * R @ mx

DIST_BINS = [(0, 5), (5, 10), (10, 20), (20, 30)]

def metrics_3d(P_ours, P_nasa, C):
    """Erreurs 3D dans le repère rover (NASA déjà transformée), points appariés au même pixel."""
    if len(P_ours) < 10: return dict(n=len(P_ours))
    e = np.linalg.norm(P_ours - P_nasa, axis=1)
    r_o, r_n = np.linalg.norm(P_ours - C, axis=1), np.linalg.norm(P_nasa - C, axis=1)
    sub = np.random.default_rng(0).choice(len(e), min(50000, len(e)), replace=False)
    s_u = umeyama(P_ours[sub], P_nasa[sub], True)[0]
    out = dict(n=int(len(e)), err_med=float(np.median(e)), err_moy=float(e.mean()), rmse=float(np.sqrt((e ** 2).mean())),
               err_rel_med=float(np.median(e / r_n)), echelle_mediane=float(np.median(r_o / r_n)),
               echelle_umeyama=float(s_u), pct_err_sup_10pct=float((e / r_n > 0.10).mean()))
    for lo, hi in DIST_BINS:
        m = (r_n >= lo) & (r_n < hi)
        out[f"err_med_{lo}-{hi}m"] = float(np.median(e[m])) if m.sum() >= 30 else np.nan
        out[f"n_{lo}-{hi}m"] = int(m.sum())
    return out

def nasa_disparity(xyz_cam, ok_n, rect):
    """Disparité 'vraie' dans la géométrie rectifiée, obtenue en projetant les points NASA
    dans les deux caméras rectifiées. Renvoie aussi l'écart vertical (contrôle de rectification)."""
    P = xyz_cam[ok_n]
    pl, zl = rect_project(P, rect, rect["camL"]["C"]); pr, _ = rect_project(P, rect, rect["camR"]["C"])
    W, H = rect["size"]
    ui, vi = np.round(pl[:, 0]).astype(int), np.round(pl[:, 1]).astype(int)
    inb = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H) & (zl > 0)
    D = np.zeros((H, W), np.float32); Z = np.full((H, W), np.inf, np.float32)
    # en cas de collision on garde le point le plus proche
    order = np.argsort(-zl[inb]); ui, vi = ui[inb][order], vi[inb][order]
    D[vi, ui] = (pl[inb, 0] - pr[inb, 0])[order]; Z[vi, ui] = zl[inb][order]
    dy = (pl[inb, 1] - pr[inb, 1])
    return D, float(np.median(np.abs(dy))), float(np.percentile(np.abs(dy), 95))

def evaluate(dL, mask, rect, xyz_cam, ok_n):
    """Compare les points stéréo retenus (mask) aux points NASA du même pixel brut gauche."""
    P, _ = disparity_to_points(np.where(mask, dL, 0), rect)
    Pk = P[mask]
    uv = cahvor_project(Pk, rect["camL"])
    ui, vi = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    H, W = ok_n.shape
    inb = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    good = np.zeros(len(Pk), bool); good[inb] = ok_n[vi[inb], ui[inb]]
    m = metrics_3d(Pk[good], xyz_cam[vi[good], ui[good]], rect["camL"]["C"])
    m["points"] = int(mask.sum()); m["couverts_par_nasa"] = float(good.mean()) if len(good) else 0.0
    return m

def disparity_errors(dL, mask, D_nasa):
    m = mask & (D_nasa > 0)
    if m.sum() < 30: return {}
    e = np.abs(dL[m] - D_nasa[m])
    return dict(disp_err_med_px=float(np.median(e)), disp_err_moy_px=float(e.mean()),
                bad1=float((e > 1).mean()), bad3=float((e > 3).mean()), n_disp=int(m.sum()))

def save_ply(path, P, gray):
    with open(path, "w") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(P)}\nproperty float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for (x, y, z), g in zip(P, gray): f.write(f"{x:.3f} {y:.3f} {z:.3f} {g} {g} {g}\n")
