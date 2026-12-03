"""Render the ICML figure set from the existing scalar measurements."""
import numpy as np
from matplotlib.lines import Line2D
import make_figures as old
from plot_style import *

M, D = old.M, old.D
SAVE = save
NAMES={'fig1_demand':'fig2_demand','fig2_horizon':'fig3_horizon','fig3_precision':'fig4_precision','fig4_equalbyte':'fig5_equalbyte'}
old.save=lambda fig,name:SAVE(fig,NAMES.get(name,name))


def natural():
    fig,axs=panels(top=.73);a=axs[0]
    for j,key in enumerate(['q7b','l8b']):
        p=M['longbench_gate1']['gate1']['test_1c_longbench'][key]['policies']
        for k,marker,color in [('fixed','o',BLUE),('length_ratio','^',ORANGE)]:
            v=p[k];a[j].scatter(v['mean_mb'],100*v['test_retention'],s=25,marker=marker,color=color)
        v=M['longbench_gate1']['composite_capped_M_tau'][key]
        a[j].scatter(v['mean_mb'],100*v['test_retention'],s=65,marker='*',color=GREEN)
        a[j].axhline(95,ls='--',color=GREY,lw=.8)
        a[j].set_xlim((55,120) if key=='q7b' else (75,275));a[j].set_ylim(93,100)
        a[j].set_xlabel('KV memory (MiB)');a[j].set_ylabel('Score retention (%)')
        tag(a[j],'ab'[j],'Qwen-7B' if key=='q7b' else 'Llama-8B')
    for j,key in enumerate(['lme_q7b','lme_q14b'],start=2):
        pts=D['longmemeval'][key]
        for i,sel in enumerate(['qcc','qcc_int8','snapkv_native']):
            v=[x for x in pts if x['selector']==sel]
            a[j].plot([x['mean_mb'] for x in v],[x['mean_score'] for x in v],color=COLORS[i],marker='os^'[i])
        full=next(x for x in pts if x['selector']=='full');a[j].axhline(full['mean_score'],ls='--',color=GREY,lw=.8)
        a[j].set_xscale('log');a[j].set_ylim(.29,.44)
        a[j].set_xlabel('Recorded KV (MiB)');a[j].set_ylabel('Lexical answer score')
        tag(a[j],'cd'[j-2],'Conversation: '+('7B' if j==2 else '14B'))
    h=[Line2D([],[],color=c,marker=m,ls='none') for c,m in [(BLUE,'o'),(ORANGE,'^'),(GREEN,'*')]]
    fig.legend(h,['Fixed','Length','Capped'],loc='upper center',bbox_to_anchor=(.27,.995),ncol=3,frameon=True,fancybox=False,borderpad=.25,columnspacing=.75,handlelength=1)
    h=[Line2D([],[],color=COLORS[i],marker='os^'[i]) for i in range(3)]
    fig.legend(h,['BF16 selection','INT8 selection','SnapKV'],loc='upper center',bbox_to_anchor=(.77,.995),ncol=3,frameon=True,fancybox=False,borderpad=.25,columnspacing=.6,handlelength=1)
    SAVE(fig,'fig6_natural')


def rereading():
    fig,a=plt.subplots(1,2,figsize=(3.25,2.12));fig.subplots_adjust(left=.15,right=.99,bottom=.27,top=.73,wspace=.44)
    for j,dist in enumerate(['neutral','similar']):
        ax=a[j];arms=M['rag_v2'][f'l1b_ragv2_W4_{dist}']['arms']
        ax.grid(True,color='#cecece',lw=.45);ax.set_axisbelow(True)
        for method,color,marker in [('external_rag',ORANGE,'s'),('kv_selection',BLUE,'o')]:
            pts=[p for p in arms.values() if p['paradigm']==method and p['protocol'] in ['stateless_reread','continuous']]
            ax.scatter([p['mean_total_prefill_tok']/1000 for p in pts],[p['S_end'] for p in pts],color=color,marker=marker,s=13)
            for p in pts:
                label=str(p['capacity']) if method=='kv_selection' else p['label'].split('k')[-1]
                offset=(2,4)
                if method=='kv_selection':
                    if dist=='similar' and p['capacity']==512:continue
                    if dist=='similar' and p['capacity']==256:label='256/512';offset=(0,13)
                    if dist=='neutral' and p['capacity']==512:offset=(11,-2)
                    if dist=='neutral' and p['capacity']==1024:offset=(2,7)
                ax.annotate(label,(p['mean_total_prefill_tok']/1000,p['S_end']),xytext=offset,textcoords='offset points',fontsize=5.8)
        ax.set_xscale('log');ax.set_xlim(7,200);ax.set_ylim(-.05,1.18)
        ticks(ax,'x',[10,30,100]);ax.set_xlabel('Prefill (k tokens)');ax.set_ylabel(r'Survival $S_{128}$')
        tag(ax,'ab'[j],dist.capitalize())
    h=[Line2D([],[],color=BLUE,marker='o',ls='none'),Line2D([],[],color=ORANGE,marker='s',ls='none')]
    fig.legend(h,['Resident selection','BM25 reread'],loc='upper center',bbox_to_anchor=(.55,1),ncol=2,frameon=True,fancybox=False,borderpad=.2,handlelength=1,columnspacing=.8)
    SAVE(fig,'fig7_rereading')


def main():
    (ROOT / "figures").mkdir(exist_ok=True)
    for f in [old.fig1,old.fig2,old.fig3,old.fig4,natural,rereading]:f()
    print('Six data figure groups rendered.')

if __name__=='__main__':main()
