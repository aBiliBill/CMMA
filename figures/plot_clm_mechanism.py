"""Run python plot_clm_mechanism.py next to ap.csv. Requires matplotlib. Source AP in percent."""
from pathlib import Path
import csv
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

out = Path(__file__).resolve().parent
mpl.rcParams.update({
    'font.family':'serif', 'font.serif':['Times New Roman','Liberation Serif','DejaVu Serif'],
    'font.size':9,'axes.linewidth':.62,'axes.edgecolor':'#3a3a3a',
    'xtick.major.size':2.5,'ytick.major.size':2.5,
    'xtick.major.width':.55,'ytick.major.width':.55,
    'xtick.major.pad':3,'ytick.major.pad':3,
    'hatch.linewidth':.38, 'svg.fonttype':'none','pdf.fonttype':42,
    'savefig.facecolor':'white','savefig.dpi':360,
})
sets = ['University','Transfer']
names = ['(a)  University-1652','(b)  Transfer to SUES-200']
order = ['global','raw_pooled','residual_pooled','raw_maxsim','residual_maxsim']
with (out/'ap.csv').open(encoding='utf-8-sig',newline='') as f:
    data = {(row['dataset'],row['variant']): {k:float(row[k]) for k in ('D2S_AP','S2D_AP','mean_AP')}
            for row in csv.DictReader(f)}
assert all(abs((v['D2S_AP']+v['S2D_AP'])/2-v['mean_AP'])<1e-8 for v in data.values())

def style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#c6c6c6',linestyle=(0,(2,2)),linewidth=.42)
    ax.tick_params(labelsize=8.75)
def legend(obj,handles,labels,**kw):
    lg=obj.legend(handles,labels,ncol=len(labels),loc='upper center',fancybox=False,
        framealpha=1,edgecolor='#aaa',handlelength=2.05,handletextpad=.48,
        borderpad=.27,columnspacing=1.85,**kw)
    lg.get_frame().set_linewidth(.52)
def bars():
    fig,axes=plt.subplots(1,2,figsize=(7.06,2.46131))
    fig.subplots_adjust(left=.075,right=.994,top=.971,bottom=.30,wspace=.134)
    x=[0,1.12,2.12,3.26,4.26]
    edge='#303346'; textures=['..','oo']
    for ds,title,ax,colors in zip(sets,names,axes,[['#DFE9F9','#99B7E2'],['#EBE2F5','#B9A0DA']]):
        style(ax)
        top=102
        ax.set(xlim=(-.571,4.98),ylim=(78,top))
        ax.set_yticks([78,82,86,90,94,98])
        ax.set_xticks(x,['Global','Raw','Residual','Raw','Residual (CLM)'])
        ax.tick_params(axis='x',length=0,labelsize=8.3,pad=4)
        handles=[]
        for j,metric in enumerate(['D2S_AP','S2D_AP']):
            vals=[data[ds,k][metric] for k in order]
            xx=[xi+(.235 if j else -.235) for xi in x]
            bstyle=dict(facecolor=colors[j],edgecolor=edge,lw=.6,hatch=textures[j])
            ax.bar(xx,[v-78 for v in vals],bottom=78,width=.464,**bstyle,zorder=3)
            for xpos,v in zip(xx,vals):
                ax.annotate(f'{v:.2f}',(xpos,v),ha='center',va='bottom',xytext=(0,1.5),
                            textcoords='offset points',fontsize=7.35)
            handles.append(Patch(**bstyle))
        legend(ax,handles,['D→S','S→D'],handleheight=1.3,fontsize=8.1,bbox_to_anchor=(.5,1.002))
        for start,end,tag in [(x[1],x[2],'Early pooling'),(x[3],x[4],'Regional MaxSim')]:
            ax.plot([start-.42,end+.42],[-.126,-.126],transform=ax.get_xaxis_transform(),lw=.49,color='#666',clip_on=False)
            ax.text((start+end)/2,-.149,tag,fontsize=8.5,ha='center',va='top',transform=ax.get_xaxis_transform())
        ax.text(.5,-.325,title,transform=ax.transAxes,ha='center',va='center',fontsize=10.3)
    axes[0].set_ylabel('AP (%)',fontsize=10.2,labelpad=5)
    fig.savefig(out / 'fig4.pdf')
    fig.savefig(out / 'fig4.svg', metadata={'Date': None})
    plt.close(fig)

if __name__=='__main__':
    bars()

