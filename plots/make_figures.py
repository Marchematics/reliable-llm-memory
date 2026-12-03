"""Render existing measurements and already-fitted curves, with no model execution."""

from __future__ import annotations

import json

import numpy as np

from matplotlib.lines import Line2D

from plot_style import *

D = json.loads((ROOT / "results/summary.json").read_text())

M, F = D["master"], D["fit"]

def short(model):
    return {"Meta-Llama-3.1-8B-Instruct": "Llama-8B", "Llama-3.2-1B-Instruct": "Llama-1B",
            "Qwen2.5-7B-Instruct": "Qwen-7B", "Qwen2.5-14B-Instruct": "Qwen-14B",
            "qwen25-1.5b": "Qwen-1.5B", "qwen25-3b": "Qwen-3B"}.get(model, model)

def fig1():
    fig, axs = panels(top=0.73)
    a = axs[0]; cells = M["scaling"]["alpha_beta"]["cells"]
    models = ["Meta-Llama-3.1-8B-Instruct", "Qwen2.5-7B-Instruct", "Qwen2.5-14B-Instruct", "Llama-3.2-1B-Instruct"]
    handles = []
    for i, model in enumerate(models):
        for j, filt in enumerate([lambda c:c["L"] == 8192, lambda c:c["W"] == 4]):
            pts = sorted([(c["W"] if j == 0 else c["L"]/1024, c["slots"]) for c in cells if c["model"] == model and filt(c)])
            if pts:
                h, = a[j].plot(*zip(*pts), marker=["o","s","^","D"][i], color=COLORS[i], label=short(model))
                if not any(x.get_label() == h.get_label() for x in handles): handles.append(h)
    for ax in a[:2]:
        ax.set_xscale("log", base=2); ax.set_yscale("log", base=2)
        ticks(ax,"y",[256,1024,4096]); ax.set_ylabel(r"Qualifying slots $M^*$")
    ticks(a[0],"x",[4,8,16,32]); a[0].set_xlabel(r"Information demand $W$")
    ticks(a[1],"x",[8,16,32,64,128]); a[1].set_xlabel("Context length (Ki tokens)")
    ab = M["scaling"]["alpha_beta"]
    for i,(key,label) in enumerate([("alpha",r"$\alpha$ (demand)"),("beta",r"$\beta$ (length)")]):
        p,ci = ab[key],ab[key+"_ci95"]
        a[2].errorbar(p,1-i,xerr=[[p-ci[0]],[ci[1]-p]],fmt="o",color=COLORS[i],capsize=3)
    a[2].axvline(0,ls=":",color=GREY,lw=0.8); a[2].set_ylim(-0.7,1.7)
    a[2].set_yticks([1,0],[r"$\alpha$",r"$\beta$"]);a[2].set_xlabel("Exponent (95% bootstrap CI)")
    cc=M["scaling"]["colab_cells"]
    for i,c in enumerate(cc):
        lo,hi=c["predicted_min_qualifying_slots"]; obs=c["observed_min_tested_slots"]
        a[3].plot([lo,hi],[2-i]*2,color="#b8b8b8",lw=7,solid_capstyle="butt")
        a[3].scatter(obs,2-i,marker="<" if c["lower_grid_censored"] else "o",s=26,color=BLUE,zorder=3)
    a[3].set_xscale("log",base=2);ticks(a[3],"x",[512,1024,2048]);a[3].set_xlim(350,2800)
    a[3].set_yticks([2,1,0],["14B, W4","14B, W16","7B, 64K"]);a[3].set_ylim(-0.7,2.7)
    a[3].set_xlabel("Predicted / observed slots")
    for ax,l,t in zip(a,"abcd",["Demand at 8K","Length at W4","Scaling exponents","Prospective checks"]):tag(ax,l,t)
    legend(fig,handles,[h.get_label() for h in handles],ncol=4)
    save(fig,"fig1_demand")

def fig2():
    fig,axs=panels(top=0.72);a=axs[0]
    specs=[("Llama-3.2-1B-Instruct",16384),("Meta-Llama-3.1-8B-Instruct",8192),("Qwen2.5-7B-Instruct",8192)]
    allcells=[c for w in D["waves"] for c in w["census_pairs"]]
    for ax,(model,L),letter in zip(a,specs,"abc"):
        c=next(c for c in allcells if c["model"]==model and c["length"]==L and c["records"]==4 and c["distractor"]=="neutral" and c["reveal"]=="known" and c["placement"]=="tail")
        for i,b in enumerate([256,512,1024,2048]):
            arm=next(x for x in c["arms"] if x["selector"]=="qcc" and x["slots"]==b)
            hs=arm["protocols"]["continuous"]["horizons"];x=sorted(map(int,hs))
            ax.plot(x,[hs[str(t)]["obs_risk"] for t in x],marker="os^D"[i],color=COLORS[i])
            reset=arm["protocols"]["reset"]["horizons"]
            ax.plot(x,[reset[str(t)]["obs_risk"] for t in x],ls="--",color=COLORS[i],lw=0.8)
        ax.set_xscale("log",base=2);ticks(ax,"x",[16,32,64,128]);ax.set_ylim(-0.03,1.03)
        ax.set_xlabel(r"Task horizon $T$");ax.set_ylabel(r"Whole-task risk $R_T$")
        tag(ax,letter,f"{short(model)}, n={c['test_n']}")
    for c in M["scaling"]["hazard_law"]["cells"]:
        e=c["loo_abs_log_err"]; a[3].scatter(e["exp"],e["power"],s=18,color=BLUE,edgecolor="white",linewidth=0.3)
    a[3].plot([0,3.5],[0,3.5],ls="--",color=GREY,lw=0.8)
    a[3].set_xlim(0,3.5);a[3].set_ylim(0,3.5)
    a[3].set_xlabel("Exponential LOO error");a[3].set_ylabel("Power-law LOO error")
    tag(a[3],"d","15 multi-budget cells")
    hs=[Line2D([],[],color=COLORS[i],marker="os^D"[i],label=f"{b} slots") for i,b in enumerate([256,512,1024,2048])]
    hs += [Line2D([],[],color="black",ls="-",label="Continuous"),Line2D([],[],color="black",ls="--",label="Reset")]
    legend(fig,hs,[h.get_label() for h in hs],ncol=6)
    save(fig,"fig2_horizon")

def fig3():
    fig,axs=panels(rows=2,height=3.55,top=0.85,bottom=0.13,wspace=0.38)
    for j,(job,title) in enumerate([("v2_l1b_8k","Llama-1B"),("v2_q3b_8k","Qwen-3B"),("v2_q7b_8k","Qwen-7B"),("v2_phi35_8k","Phi-3.5-mini")]):
        s=D["surfaces"][job];f=F["fits_2d_kivi"][job]
        for b in [16,8,4,3,2]:
            pts=sorted([x for x in s["arms"] if x["selector"]=="snapkv" and x["bits"]==b],key=lambda x:x["slots"])
            x=np.array([p["slots"] for p in pts])
            axs[0,j].plot(x,[p["mean_nll"] for p in pts],marker="o",color=BITS[b],lw=0.9)
            nonzero=[p for p in pts if p["mean_kl_nats"] > 0]
            axs[1,j].plot([p["slots"] for p in nonzero],[p["mean_kl_nats"] for p in nonzero],ls="none",marker="o",color=BITS[b])
            for p in pts:
                if p["mean_kl_nats"] == 0:
                    axs[1,j].scatter(p["slots"],2e-4,marker="v",s=16,color=BITS[b],clip_on=False,zorder=5)
            grid=np.geomspace(x.min(),x.max(),120)
            y=f["C"]*np.maximum(0,grid**(-f["alpha_M"])-s["ctx_len"]**(-f["alpha_M"]))+f["Q"]*2**(-2*f["alpha_b"]*b)
            axs[1,j].plot(grid,np.maximum(1e-7,y),color=BITS[b],lw=0.9)
        for row in [0,1]:
            ax=axs[row,j];ax.set_xscale("log",base=2);ticks(ax,"x",[64,512,8192],["64","512","8K"])
            ax.set_xlim(53,9800)
        axs[0,j].axhline(s["mean_full_nll"],color="#aaaaaa",ls=":",lw=0.8)
        axs[0,j].set_ylabel("NLL (nats/token)" if j==0 else "")
        axs[1,j].set_yscale("log");axs[1,j].set_ylim(2e-4,4)
        axs[1,j].set_ylabel("KL (nats/token)" if j==0 else "")
        axs[1,j].set_xlabel(r"Prompt slots $M_p$")
        tag(axs[0,j],"abcd"[j],title)
    h=[Line2D([],[],color=BITS[b],marker="o",label=f"{b}-bit") for b in [16,8,4,3,2]]
    legend(fig,h,[x.get_label() for x in h],ncol=5)
    save(fig,"fig3_precision")

def fig4():
    """Plot encoded prompt state plus the recorded BF16 working history."""
    data = M['quant']
    fig, axs = panels(height=2.18, top=.74, bottom=.25)
    specs = [('l8b_quant_W4', 'Llama-8B, W4'),
             ('l8b_quant_W16', 'Llama-8B, W16'),
             ('q7b_quant_W4', 'Qwen-7B, W4'),
             ('q7b_quant_W16', 'Qwen-7B, W16')]
    for ax, (key, title), letter in zip(axs[0], specs, 'abcd'):
        arms = data[key]['arms']
        for i, prefix in enumerate(['qcc_bf16@', 'qcc_int8@', 'snapkv_bf16@']):
            pts = sorted([p for p in arms if p['protocol'] == 'continuous'
                          and p['label'].startswith(prefix)],
                         key=lambda p: p['encoded_peak_bytes'])
            x = [p['encoded_peak_bytes'] / 2**20 for p in pts]
            y = np.array([p['S128'] for p in pts])
            ci = np.array([p['ci95'] for p in pts])
            ax.errorbar(x, y, yerr=[y - ci[:, 0], ci[:, 1] - y],
                        color=COLORS[i], marker='os^'[i], capsize=1.5,
                        elinewidth=.55, capthick=.55, zorder=3-i)
        full = next(p for p in arms if p['protocol'] == 'continuous'
                    and p['label'] == 'full_bf16')
        ax.axhline(full['S128'], ls='--', color=GREY, lw=.9)
        ax.axhline(.9, ls=':', color='#333333', lw=.8)
        ax.set_xscale('log', base=2)
        if key.startswith('l8b'):
            ticks(ax, 'x', [32, 64, 128, 256])
            ax.set_xlim(27, 420)
        else:
            ticks(ax, 'x', [14, 28, 56, 112])
            ax.set_xlim(12, 185)
        ax.set_ylim(-.04, 1.04)
        ax.set_xlabel('Encoded peak state (MiB)')
        ax.set_ylabel(r'Task success $S_{128}$')
        tag(ax, letter, title)
    handles = [Line2D([], [], color=COLORS[i], marker='os^'[i]) for i in range(3)]
    handles.extend([Line2D([], [], color=GREY, ls='--'),
                    Line2D([], [], color='#333333', ls=':')])
    legend(fig, handles, ['16-bit prompt', '8-bit prompt', 'SnapKV (16-bit)', 'Full (16-bit)', '90% target'], ncol=5)
    save(fig, 'fig4_equalbyte')

FIGURES = [fig1,fig2,fig3,fig4]
