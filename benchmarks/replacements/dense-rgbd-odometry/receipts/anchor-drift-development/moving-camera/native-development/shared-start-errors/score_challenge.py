"""Independently rescore a two-worker primary-pose correction on all frames of an opened track."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile


from decompose import BENCH, DEV, HERE, frame_errors, read_meshes, read_references
from audit_local_sdk_identity import expected_sources
from score_ycbm_common_start import compare_track


def evaluate(cache, meshes, packets, scene, name, parent_revision="da8874e", trial_revision="42bc199", require_seed=False):
    source = HERE.parents[1]/"first-metric-link/sparse-scene/native-ten.json"
    previous = json.loads(source.read_bytes())
    row, = [r for r in previous["tracks"] if (r["scene"],r["object"])==(scene,name)]
    mesh,expected = read_meshes(meshes,{name})[name]
    if row["model_sha256"]!=expected:
        raise ValueError("mesh digest differs")
    native_file=DEV/"matched-t4/integrated-all-open"/scene/"control-tracks.tar.gz"
    with tarfile.open(native_file) as t:
        native=t.extractfile(name+".json.gz").read()
    if hashlib.sha256(native).hexdigest()!=row["control_sha256"]:
        raise ValueError("native digest differs")
    native=json.loads(gzip.decompress(native))
    folder, = [cache/(tag+"-transfer")/"data/truth"/scene for tag in
               ("link","metric","rotation","prior","spatial") if (cache/(tag+"-transfer")/"data/truth"/scene).is_dir()]
    truth=read_references(folder,native["frames"])[name]
    repo=BENCH.parents[2]
    sources={}
    for arm,sdk in (("parent",parent_revision),("trial",trial_revision)):
        rev=subprocess.check_output(["git","-C",str(repo),"rev-parse",sdk],text=True).strip()
        harness=BENCH/"replay_dex_observations.py"
        identity=expected_sources(repo,rev,harness)
        identity[harness.name]=hashlib.sha256(subprocess.check_output(
            ["git","-C",str(repo),"show",f"{rev}:{harness.relative_to(repo)}"])).hexdigest()
        f=packets/(arm+".json.gz")
        raw=json.loads(gzip.decompress(f.read_bytes()))
        if (raw["implementation"]["python_sources"]!=identity or raw["backend"]!="sdk-cuda"
            or any(raw[k]!=native[k] for k in ("first_visible","frames","object","scene","decoded_inputs_sha256"))):
            raise ValueError("worker, input or stream mismatch")
        sources[arm]=raw
    a,b=sources.values()
    for key in ("host_boot_sha256","gpu","initial_geometry_evidence"):
        if a.get(key)!=b.get(key) or (key in a)!=(key in b):
            raise ValueError("hardware or initialization mismatch")
    for key in ("metric_depth_prior","libraries"):
        if a["implementation"][key]!=b["implementation"][key]:
            raise ValueError("different runtime or weights")
    checks={e["frame"]:e["temporal"] for e in b.get("pose_checks",[]) if e.get("temporal")}
    scores={}; errors={}
    for arm,raw in sources.items():
        scores[arm]=compare_track(dict(candidate=raw["poses"],control=native["poses"]),truth,row["first_visible"],mesh)
        start=scores[arm]["shared_anchor"]
        if start!=row["shared_anchor"] or scores[arm]["common"]["control"]!=row["common"]["control"]:
            raise ValueError("different native scoring gauge")
        err=frame_errors(raw["poses"][start:],truth[start:],mesh,scores[arm]["common"]["candidate"])
        errors[arm]={e["frame"]+start:e for e in err}
    changes=[]
    for i,(p,q) in enumerate(zip(a["poses"],b["poses"],strict=True)):
        check=checks.get(i,{})
        method=check.get("method")
        if method=="primary_challenged_by_two_measured_surfaces":
            witnesses=check["witnesses"]
            origins=[v["source_frame_index"] for v in witnesses]
            if require_seed:
                proof=witnesses[0].get("gauge_proof")
                if not proof or not 0<=proof["seed"]<=origins[0]:
                    raise ValueError(f"missing measured gauge proof at {i}")
                if proof["method"]=="first_measured_gauge_source":
                    if proof["seed"]!=origins[0] or proof["seed_hash"]!=witnesses[0]["source_hash"]:
                        raise ValueError("gauge seed identity mismatch")
                elif (proof["method"]!="measured_surface_link_to_initial_gauge"
                    or proof["source_hash"]!=witnesses[0]["source_hash"]
                    or proof["center_distance_m"]>.010 or proof["angle_deg"]>5
                    or any(proof[k]["score"]<=.5 or proof[k]["rival_margin"]<=.06 for k in ("fit","validation"))):
                    raise ValueError(f"unverified measured link to gauge seed at {i}")
            if (len(origins)!=2 or abs(origins[0]-origins[1])<8 or any(not 0<=j<i for j in origins)
                or check["witness_center_distance_m"]>.010 or check["witness_angle_deg"]>5
                or any(w[fold]["score"]<=.5 or w[fold]["rival_margin"]<=.06 for w in witnesses for fold in ("fit","validation"))):
                raise ValueError(f"invalid primary replacement at {i}")
        if p==q:continue
        changes.append(dict(frame=i,method=method,change="lost" if q is None else "added" if p is None else "altered",
                            parent=errors["parent"].get(i),trial=errors["trial"].get(i),evidence=check))
    return dict(scene=scene,object=name,checksums={arm:hashlib.sha256((packets/(arm+".json.gz")).read_bytes()).hexdigest()
                for arm in sources},native_sha256=row["control_sha256"],scoring_mesh=expected,
                scores=scores,changes=changes)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("cache","meshes","packets"):
        p.add_argument(k,type=Path)
    p.add_argument("scene")
    p.add_argument("name")
    p.add_argument("--parent-revision",default="da8874e")
    p.add_argument("--trial-revision",default="42bc199")
    p.add_argument("--require-seed",action="store_true")
    print(json.dumps(evaluate(**vars(p.parse_args())),indent=2,allow_nan=False))
