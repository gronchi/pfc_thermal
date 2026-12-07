"""Generate a matched constant-property solidFoam case for a stepped button.

Geometry and optical projection come from DiMESHeadGeometry. Constant material
properties are deliberate cross-code controls, not fits to the discharge.
"""
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import numpy as np
from ..materials import Material
from .openfoam_mesh import tetrahedral_button_mesh, mesh_topology, write_poly_mesh, foam_header


@dataclass(frozen=True)
class FoamButtonSettings:
    end_time: float = 6.
    pulse_time: float = 6.
    dt: float = .005
    q_parallel: float = 40e6
    alpha_deg: float = 1.5
    h_side: float = 750.
    h_lip: float = 750.
    T_initial: float = 300.
    T_vessel: float = 300.
    T_rear: float = 300.
    G_ta: float = 0.
    G_ceramic: float = 0.
    G_thermocouple: float = 0.
    sample_k: float = 135.
    sample_cp: float = 140.
    sample_rho: float = 19300.
    sample_eps: float = .25
    holder_k: float = 85.
    holder_cp: float = 1200.
    holder_rho: float = 1800.
    holder_eps: float = .85

    def __post_init__(self):
        if not all(np.isfinite(v) for v in asdict(self).values()):
            raise ValueError("All case settings must be finite")
        if min(self.end_time, self.dt, self.T_initial, self.T_vessel, self.T_rear,
               self.sample_k, self.sample_cp, self.sample_rho,
               self.holder_k, self.holder_cp, self.holder_rho) <= 0:
            raise ValueError("Times, temperatures and bulk properties must be positive")
        if min(self.pulse_time, self.q_parallel, self.h_side, self.h_lip,
               self.G_ta, self.G_ceramic, self.G_thermocouple) < 0:
            raise ValueError("Loads and contact/support conductances must be nonnegative")
        if not 0 < self.alpha_deg < 90 or not 0 <= min(self.sample_eps,self.holder_eps) <= max(self.sample_eps,self.holder_eps) <= 1:
            raise ValueError("Invalid incidence angle or emissivity")
        for time in (self.end_time, min(self.pulse_time, self.end_time)):
            if abs(time/self.dt-round(time/self.dt)) > 1e-8:
                raise ValueError("End/pulse times must align with dt for matched code comparisons")

    def materials(self):
        return (Material("W_OpenFOAM_constant", self.sample_rho, self.sample_k, self.sample_cp,
                          emissivity=self.sample_eps, melting_point=3695.),
                Material("C_OpenFOAM_constant", self.holder_rho, self.holder_k, self.holder_cp,
                          emissivity=self.holder_eps, melting_point=3800.))


def face_metrics(points, items):
    faces = np.asarray([face for face,_ in items])
    xyz = points[faces]
    normal = np.cross(xyz[:,1]-xyz[:,0], xyz[:,2]-xyz[:,0])
    twice_area = np.linalg.norm(normal, axis=1)
    return xyz.mean(axis=1), normal/twice_area[:,None], twice_area/2


def perpendicular_patch_flux(geometry, settings, centers, normals, patch):
    if patch not in ("top_tungsten", "exposed_wall_tungsten", "top_graphite"):
        return np.zeros(len(centers))
    alpha = np.radians(settings.alpha_deg)
    walls = np.full(len(centers), patch == "exposed_wall_tungsten")
    visible = geometry.incident_visibility(centers,settings.alpha_deg,walls)
    projection = np.maximum(-normals[:,1]*np.cos(alpha)+normals[:,2]*np.sin(alpha), 0.)
    return settings.q_parallel*projection*visible


def _field(name, dimensions, patches, initial=300.):
    return (foam_header(name, "volScalarField", "0")+f"dimensions {dimensions};\n"
            +f"internalField uniform {initial:.16g};\nboundaryField\n{{\n"
            +"\n".join(f"{key}\n{{\n{value}\n}}" for key,value in patches.items())+"\n}\n")


def generate_button_case(case, geometry, settings=None, sample_size=.0005, holder_size=.002):
    case = Path(case)
    s = settings or FoamButtonSettings()
    if case.exists() and any(case.iterdir()):
        raise FileExistsError("Choose a fresh case directory or reuse the existing case without regenerating it")
    points, cells, material = tetrahedral_button_mesh(geometry, sample_size, holder_size)
    internal, patches, centers, volumes = mesh_topology(points, cells, material, geometry)
    for directory in ("0", "system", "constant"):
        (case/directory).mkdir(parents=True, exist_ok=True)
    write_poly_mesh(case, points, cells, material, internal, patches)
    metrics = {name: face_metrics(points, items) for name,items in patches.items()}
    rear_area = metrics["rear_tungsten"][2].sum()
    t_patches, q_patches = {}, {}
    patch_summary = {}
    for name, items in patches.items():
        xyz, normals, areas = metrics[name]
        q = perpendicular_patch_flux(geometry, s, xyz, normals, name)
        patch_summary[name] = dict(faces=len(items), area_m2=float(areas.sum()),
                                    q_perp_max_W_m2=float(q.max()),
                                    input_power_W=float(np.sum(q*areas)))
        q_patches[name] = (f"    type fixedValue;\n    value nonuniform List<scalar>\n{len(q)}\n(\n"
                            +"\n".join(f"{v:.16g}" for v in q)+"\n);\n")
        if name.startswith(("side_", "lip_")):
            h = s.h_lip if name.startswith("lip_") else s.h_side
            if h == 0:
                t_patches[name] = "    type zeroGradient;"
            else:
                t_patches[name] = ("    type compressible::turbulentTemperatureRadCoupledMixed;\n"
                    "    Tnbr T;\n    qr none;\n    qrNbr none;\n    kappaMethod solidThermo;\n"
                    f"    thicknessLayers ({1/h:.16g});\n    kappaLayers (1);\n    value uniform {s.T_initial:.16g};")
            continue
        is_w = "tungsten" in name
        k, eps = (s.sample_k, s.sample_eps) if is_w else (s.holder_k, s.holder_eps)
        exposed = name in ("top_tungsten", "exposed_wall_tungsten", "top_graphite")
        reservoir = s.T_vessel if exposed else s.T_rear
        incoming = f"(time() <= {s.pulse_time:.16g} ? qPerp : 0)" if exposed else "0"
        loss = f"{eps:.16g}*5.670374419e-8*(pow(T,4)-{reservoir**4:.16g})"
        if name == "rear_tungsten":
            h_rear = (s.G_ta+s.G_ceramic+s.G_thermocouple)/rear_area
            loss += f"+{h_rear:.16g}*(T-{s.T_rear:.16g})"
        t_patches[name] = ("    type exprMixed;\n    valueExpr \"300\";\n"
                            f'    gradientExpr "({incoming}-({loss}))/{k:.16g}";\n'
                            f'    fractionExpr "0";\n    value uniform {s.T_initial:.16g};')
    (case/"0/T").write_text(_field("T", "[0 0 0 1 0 0 0]", t_patches, s.T_initial), encoding="ascii")
    (case/"0/qPerp").write_text(_field("qPerp", "[1 0 -3 0 0 0 0]", q_patches, 0), encoding="ascii")
    (case/"0/p").write_text(_field("p", "[1 -1 -2 0 0 0 0]", {"\".*\"": "    type zeroGradient;"}, 101325), encoding="ascii")
    thermo = (foam_header("thermophysicalProperties", "dictionary", "constant")
              +"thermoType { type heSolidThermo; mixture pureZoneMixture; transport constIso; "
              "thermo hConst; equationOfState rhoConst; specie specie; energy sensibleEnthalpy; }\nmixture\n{\n")
    for name, k, cp, rho, mass in (("none",s.sample_k,s.sample_cp,s.sample_rho,183.84),
                                    ("tungsten",s.sample_k,s.sample_cp,s.sample_rho,183.84),
                                    ("graphite",s.holder_k,s.holder_cp,s.holder_rho,12.011)):
        thermo += (f"{name}\n{{\n    specie {{ molWeight {mass}; }}\n    transport {{ kappa {k}; }}\n"
                   f"    thermodynamics {{ Hf 0; Cp {cp}; }}\n    equationOfState {{ rho {rho}; }}\n}}\n")
    (case/"constant/thermophysicalProperties").write_text(thermo+"}\n", encoding="ascii")
    functions = ("    readQ\n    {\n        type readFields;\n        libs (fieldFunctionObjects);\n"
                  "        fields (qPerp);\n        readOnStart true;\n    }\n")
    for zone in ("tungsten", "graphite"):
        functions += (f"    mean_{zone}\n    {{\n        type volFieldValue;\n        libs (fieldFunctionObjects);\n"
                       f"        regionType cellZone;\n        name {zone};\n        operation volAverage;\n"
                       "        fields (T);\n        writeControl timeStep;\n        writeInterval 1;\n        writeFields false;\n    }\n")
    (case/"system/controlDict").write_text(foam_header("controlDict", "dictionary")
        +f"application solidFoam;\nstartFrom startTime;\nstartTime 0;\nstopAt endTime;\nendTime {s.end_time};\n"
        +f"deltaT {s.dt};\nwriteControl runTime;\nwriteInterval {min(.05,s.end_time)};\n"
        +"purgeWrite 0;\nwriteFormat ascii;\nwritePrecision 12;\nwriteCompression off;\n"
        +"timeFormat general;\ntimePrecision 12;\nrunTimeModifiable false;\nfunctions\n{\n"+functions+"}\n", encoding="ascii")
    (case/"system/fvSchemes").write_text(foam_header("fvSchemes", "dictionary")
        +"ddtSchemes { default Euler; }\ngradSchemes { default Gauss linear; }\n"
        +"divSchemes { default none; }\nlaplacianSchemes { default Gauss linear corrected; }\n"
        +"interpolationSchemes { default linear; }\nsnGradSchemes { default corrected; }\n", encoding="ascii")
    (case/"system/fvSolution").write_text(foam_header("fvSolution", "dictionary")
        +'solvers\n{\n    "h.*" { solver PCG; preconditioner DIC; tolerance 1e-10; relTol 0; }\n'
        +'    T { solver PCG; preconditioner DIC; tolerance 1e-10; relTol 0; }\n}\n'
        +"SIMPLE { nNonOrthogonalCorrectors 2; }\n", encoding="ascii")
    summary = dict(geometry=asdict(geometry), physics=asdict(s), sample_size_m=sample_size,
                    holder_size_m=holder_size, cells=len(material),
                    sample_volume_m3=float(volumes[material==0].sum()),
                    analytic_sample_volume_m3=geometry.sample_volume, patches=patch_summary,
                    material_model="matched constant properties; not the default temperature-dependent Python fits")
    (case/"case_manifest.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    (case/"geometry.json").write_text(json.dumps(asdict(geometry), indent=2)+"\n", encoding="utf-8")
    np.savez_compressed(case/"mesh_arrays.npz", points=points, cells=cells, material=material,
                        centers=centers, volumes=volumes)
    (case/"button.foam").touch()
    return summary
