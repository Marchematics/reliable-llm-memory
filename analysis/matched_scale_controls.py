"""Matched-protocol factor comparison on existing scalar measurements; remote execution only."""
from __future__ import annotations
import argparse
import hashlib
import itertools
import json
import math
import os
import platform
import time
from pathlib import Path


import numpy as np
from scipy.optimize import nnls

JOBS = ("v2_q05b_8k","v2_q15b_8k","v2_q3b_8k","v2_q7b_8k","v2_q14b_8k","v2_q32b_8k")


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+".tmp")
    with temporary.open("w") as stream:
        json.dump(value,stream,indent=2,allow_nan=False)
        stream.write("\n");stream.flush();os.fsync(stream.fileno())
    os.replace(temporary,path)


def load_points(path):
    surfaces = {s["job"]:s for s in json.loads(Path(path).read_text())}
    points=[]
    for job in JOBS:
        surface=surfaces[job]
        assert surface["ctx_len"]==8192
        arms=[a for a in surface["arms"] if a["selector"]=="snapkv"]
        assert len(arms)==50
        for arm in arms:
            points.append(dict(job=job,N=surface["n_params"]/1e9,K=surface["mean_full_bytes"]/8192/1024,
                               M=arm["slots"],b=arm["bits"],L=8192,y=arm["mean_nll"],
                               bytes=int(round(arm["mean_kv_bytes"])),n_docs=surface["n_docs"]))
    assert len(points)==300
    return points


def design(points, parameters, variant):
    N=np.array([p["N"] for p in points]);M=np.array([p["M"] for p in points]);L=np.array([p["L"] for p in points])
    b=np.array([p["b"] for p in points]);K=np.array([p["K"] for p in points])
    aN,aM,ab,eta,delta=parameters
    coverage_scale=N if variant=="coverage_by_N" else K
    return np.column_stack((np.ones(len(points)),N**-aN,
                            coverage_scale**-eta*(M**-aM-L**-aM),N**-delta*2**(-2*ab*b)))


def fit(points, variant, grid, stop_time):
    y=np.array([p["y"] for p in points]);best=None;attempted=failed=0
    etas=grid["eta"] if variant in {"width_only","coupled","coverage_by_N"} else [0.]
    deltas=grid["delta"] if variant in {"quant_scale_only","coupled","coverage_by_N"} else [0.]
    for parameters in itertools.product(grid["alpha_N"],grid["alpha_M"],grid["alpha_b"],etas,deltas):
        if attempted%256==0 and time.monotonic()>stop_time:
            raise TimeoutError("Declared CPU time budget exhausted.")
        X=design(points,parameters,variant)
        attempted+=1
        try:
            amplitudes,residual=nnls(X,y,maxiter=100)
        except RuntimeError:
            failed+=1
            continue
        mse=float(residual**2/len(points))
        if best is None or mse<best[0]-1e-15:
            best=(mse,amplitudes.copy(),parameters)
    if best is None:
        raise RuntimeError(f"All fits failed for {variant}.")
    mse,amplitudes,parameters=best
    return dict(variant=variant,amplitudes=amplitudes.tolist(),parameters=list(parameters),
                train_rmse=math.sqrt(mse),train_r2=1-mse/float(np.var(y)),
                attempted=attempted,failed=failed)


def metrics(observed, predicted):
    observed=np.asarray(observed,dtype=float);predicted=np.asarray(predicted,dtype=float)
    residual=predicted-observed
    rss=float(residual@residual);variance=float(np.sum((observed-observed.mean())**2))
    return dict(n=len(observed),mae=float(np.mean(abs(residual))),rmse=math.sqrt(rss/len(observed)),
                r2=None if variance==0 else 1-rss/variance,
                mre_pct=None if np.any(observed==0) else float(100*np.mean(abs(residual)/abs(observed))))


def evaluate(test, predictions):
    indexed={(p["M"],p["b"]):i for i,p in enumerate(test)};full=indexed[(8192,16)]
    y=np.array([p["y"] for p in test]);result={}
    compressed=[i for i in range(len(test)) if i!=full]
    coverage=[i for i,p in enumerate(test) if p["b"]==16 and i!=full]
    quant=[i for i,p in enumerate(test) if p["b"]<16]
    quant_anchor=[indexed[(test[i]["M"],16)] for i in quant]
    for name,pred in predictions.items():
        pred=np.asarray(pred)
        result[name]=dict(complete_nll=metrics(y,pred),
                          compression_penalty=metrics(y[compressed]-y[full],pred[compressed]-pred[full]),
                          coverage=metrics(y[coverage]-y[full],pred[coverage]-pred[full]),
                          same_width_quantization=metrics(y[quant]-y[quant_anchor],pred[quant]-pred[quant_anchor]))
        choices=[]
        for ceiling in sorted(p["bytes"] for p in test):
            feasible=[i for i,p in enumerate(test) if p["bytes"]<=ceiling]
            oracle=min(feasible,key=lambda i:(y[i],test[i]["bytes"],test[i]["b"],test[i]["M"]))
            chosen=min(feasible,key=lambda i:(pred[i],test[i]["bytes"],test[i]["b"],test[i]["M"]))
            choices.append(dict(ceiling_bytes=ceiling,oracle=[test[oracle]["M"],test[oracle]["b"]],
                                selected=[test[chosen]["M"],test[chosen]["b"]],regret=float(y[chosen]-y[oracle])))
        result[name]["budget"]=dict(n=len(choices),exact=sum(c["selected"]==c["oracle"] for c in choices),
                                     mean_regret_millinats=1000*sum(c["regret"] for c in choices)/len(choices),
                                     max_regret_millinats=1000*max(c["regret"] for c in choices),choices=choices)
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--protocol",type=Path,required=True);parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    protocol=json.loads(args.protocol.read_text());points=load_points(args.input)
    started=time.monotonic();stop_time=started+protocol["cpu_max_seconds"]
    source=Path(__file__)
    receipt=dict(input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
                 protocol_sha256=hashlib.sha256(args.protocol.read_bytes()).hexdigest(),
                 source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                 retrospective=True,original_frozen_predictions_modified=False,cpu_threads=os.environ.get("OMP_NUM_THREADS"),
                 n_points=300,log_N_K_correlation=float(np.corrcoef(np.log([p["N"] for p in points]),np.log([p["K"] for p in points]))[0,1]))
    write_json(args.out/"receipt.json",receipt)
    folds=[]
    try:
        # Report the known 32B test first, while preserving all other held-out scales.
        for target in (JOBS[-1],*JOBS[:-1]):
            train=[p for p in points if p["job"]!=target];test=[p for p in points if p["job"]==target]
            models={};predictions={}
            for variant in protocol["variants"]:
                model=fit(train,variant,protocol["shared_grid"],stop_time);models[variant]=model
                predictions[variant]=(design(test,model["parameters"],variant)@np.array(model["amplitudes"])).tolist()
                write_json(args.out/"progress.json",dict(target=target,completed_variant=variant,elapsed_seconds=time.monotonic()-started))
                print(target,variant,'train_rmse',round(model['train_rmse'],6),'fits',model['attempted'],flush=True)
            available={p["job"]:p["N"] for p in train};target_N=test[0]["N"]
            nearest=min(available,key=lambda key:abs(math.log(available[key]/target_N)))
            curve={(p["M"],p["b"]):p["y"] for p in train if p["job"]==nearest}
            predictions['nearest_curve']=[curve[(p["M"],p["b"])] for p in test]
            full_i=next(i for i,p in enumerate(test) if (p["M"],p["b"])==(8192,16))
            predictions['hybrid_nearest']=[predictions['coupled'][full_i]+y-curve[(8192,16)] for y in predictions['nearest_curve']]
            fold=dict(target=target,train_n=len(train),test_n=len(test),nearest_checkpoint=nearest,
                      target_documents=test[0]["n_docs"],models=models,predictions=predictions,
                      metrics=evaluate(test,predictions),test_points=test)
            folds.append(fold)
            write_json(args.out/f'{target}.json',fold)
            write_json(args.out/"summary.json",dict(status='running',folds=folds,receipt=receipt,elapsed_seconds=time.monotonic()-started))
        write_json(args.out/"summary.json",dict(status='complete',folds=folds,receipt=receipt,elapsed_seconds=time.monotonic()-started))
        (args.out/"exit_status").write_text("0\n")
    except BaseException as error:
        write_json(args.out/"failure.json",dict(type=type(error).__name__,message=str(error),complete_folds=len(folds),elapsed_seconds=time.monotonic()-started))
        raise


if __name__=="__main__":
    main()
