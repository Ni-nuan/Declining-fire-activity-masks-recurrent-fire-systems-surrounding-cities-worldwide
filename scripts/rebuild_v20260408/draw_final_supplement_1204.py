"""Render the E18 and E19 review figures from the experiment tables."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from final_supplement_information_1204 import OUT

plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
    'pdf.fonttype':42,'font.size':8,'axes.spines.right':False,'axes.spines.top':False,
    'axes.linewidth':.75,'legend.frameon':False})


def save(fig,path):
    fig.savefig(path.with_suffix('.pdf'))
    fig.savefig(path.with_suffix('.png'),dpi=300)
    plt.close(fig)


def draw_e18():
    path=OUT/'E18'
    data=pd.read_csv(path/'summary.csv')
    fig,ax=plt.subplots(figsize=(4.65,1.85),layout='constrained')
    for y,row in enumerate(data.itertuples()):
        ax.hlines(y,row.delta_lo,row.delta_hi,color='#32796e',linewidth=1.5)
        ax.plot(row.delta,y,'o',color='#32796e',ms=4.5)
    ax.axvline(0,color='.6',linewidth=.8,zorder=0)
    ax.set(yticks=[0,1],yticklabels=['High-confidence detections','Active-fire days'],
        xlabel='Held-out AUC gain from adding GFA recurrence',ylim=(1.36,-.36),xlim=(-.005,.035),
        xticks=[0,.01,.02,.03])
    save(fig,path/'viirs_relative_persistence')


def draw_e19():
    path=OUT/'E19'
    d=pd.read_csv(path/'summary.csv').query('outcome == "later_recurrent"')
    fig,ax=plt.subplots(figsize=(5.35,2.95),layout='constrained')
    models=[('E09_M0','Original E09 support',.23,'#747474','o'),
            ('M0','Shared background support',0,'#bf694b','s'),
            ('M1','Shared support + background terms',-.23,'#27796f','D')]
    for name,label,offset,color,marker in models:
        at=d.stratum.to_numpy()+offset
        ax.hlines(at,d[name+'_lo']*100,d[name+'_hi']*100,color=color,linewidth=1.15)
        ax.plot(d[name]*100,at,marker,ms=4.1,color=color,label=label)
    ax.axvline(0,color='.6',linewidth=.8,zorder=0)
    ax.set(yticks=d.stratum,yticklabels=[f'Q{r.stratum}   {r.E09_support} to {r.common_background_units}'
          for r in d.itertuples()],
        xlabel='Adjusted later recurrence difference (percentage points)',
        ylabel='Historical extent quintile\n(original to shared support)',
        ylim=(2.45,5.55),xticks=np.arange(-25,101,25))
    handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,labels,ncols=3,loc='outside lower center',fontsize=7,columnspacing=1.05,handletextpad=.35)
    save(fig,path/'recurrence_background')


if __name__=='__main__':
    draw_e18()
    draw_e19()
