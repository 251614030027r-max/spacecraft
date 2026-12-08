"""Generate the seven numerical-simulation figures from the final checked plot data.

Run extract_plot_data.py with a checkout of the frozen scientific evidence to
re-extract the plotting tables. The packaged tables suffice to reproduce all
PDF figures locally, without access to GitHub or rerunning simulations.
"""
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon
from matplotlib.ticker import LogLocator, LogFormatterMathtext, NullLocator

COL, WIDE = 240/72, 492/72
METHOD = {
    'ECC': ('ECC','#C24F10','-','o'),
    'SAC_MPC': ('SAC–MPC','#0069A4','--','s'),
    'TD3_MPC': ('TD3–MPC','#12775E','-.','^'),
    'geometry_mpc': ('Staged MPC','#8C6488',':','D'),
}
MODES = {'stage':('Stage flight','#727881','#E7E9EB'),
         'bridge':('Entry transfer','#6A5192','#E8E2F0'),
         'descent':('Terminal descent','#287B49','#E2EEE4'),
         'hold':('Hold','#858585','#F3F3F3')}
INK,MUTED,RULE='#282D33','#5B636B','#B4BAC0'
BLUE,ORANGE,GREEN,PURPLE=METHOD['SAC_MPC'][1],METHOD['ECC'][1],MODES['descent'][1],MODES['bridge'][1]
OUTSIDE='#EFF1F2'; REF_DASH=(0,(3,2)); REF_DOT=(0,(1,2))
mpl.rcParams.update({'font.family':'serif','font.serif':['Liberation Serif'], 'mathtext.fontset':'cm',
    'text.color':INK,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'font.size':8,
    'axes.labelsize':7.6,'axes.titlesize':8.1,'xtick.labelsize':7.0,'ytick.labelsize':7.0,
    'legend.fontsize':7.0,'legend.frameon':False,'axes.spines.right':False,'axes.spines.top':False,
    'axes.linewidth':.55,'axes.edgecolor':'#4E5359','axes.axisbelow':True,'xtick.major.width':.55,
    'ytick.major.width':.55,'xtick.major.size':2.5,'ytick.major.size':2.5,'xtick.major.pad':2.1,
    'ytick.major.pad':2.0,'axes.labelpad':2,'lines.linewidth':1.0,'legend.handlelength':1.7,
    'legend.handletextpad':.42,'legend.borderaxespad':0,'legend.columnspacing':.95,
    'legend.labelspacing':.25,'pdf.fonttype':42,'axes.unicode_minus':True})


def panel(fig,x,y,w,h):
    return fig.add_axes([x/fig.get_figwidth(),y/fig.get_figheight(),w/fig.get_figwidth(),h/fig.get_figheight()])
def guide(ax,value,color=RULE,line=REF_DASH,label=None):
    ax.axhline(value,color=color,lw=.65,ls=line,label=label,zorder=1)
def ygrid(ax): ax.grid(axis='y',color='#E9ECEF',lw=.43)
def legend(fig,handles,labels,y,columns=None,x=.5,size=7):
    fig.legend(handles,labels,loc='center',bbox_to_anchor=(x,y/fig.get_figheight()),ncol=columns or len(handles),fontsize=size)
def method_handle(key):
    name,color,line,_=METHOD[key]; return Line2D([],[],color=color,ls=line,lw=1.25),name
def axis_time(ax,stop,ticks,show=False):
    ax.set(xlim=(0,stop),xticks=ticks);ax.tick_params(labelbottom=show,bottom=show); ygrid(ax)
    if show: ax.set_xlabel('Time (s)')
def mode_strip(ax,case,stop,labels=True):
    ax.set(xlim=(0,stop),ylim=(0,1));ax.set_axis_off()
    for mode,start,end in case['modes']:
        name,color,fill=MODES[mode]
        ax.axvspan(start,end,fc=fill,ec='white',lw=.55)
        if labels and (end-start)/stop>.13:
            short={'stage':'Stage flight','bridge':'Entry','descent':'Descent','hold':'Hold'}[mode]
            ax.text((start+end)/2,.5,short,ha='center',va='center',color=color,fontsize=6.8)
def mode_marks(ax,case,shading=False):
    for mode,start,end in case['modes']:
        if shading:ax.axvspan(start,end,color=MODES[mode][2],alpha=.4,lw=0,zorder=0)
        if start>0:ax.axvline(start,color=MODES[mode][1],lw=.55,ls=REF_DOT,alpha=.85,zorder=1)
    ax.axvline(case['time'],color=INK,lw=.60,zorder=1)


def training(data):
    ret=pd.read_csv(data/'training_return.csv'); beh=pd.read_csv(data/'training_behavior.csv')
    fig=plt.figure(figsize=(COL,2.71)); a=panel(fig,.52,1.52,2.66,.80); b=panel(fig,.52,.42,2.66,.69)
    for key in ('TD3_MPC','SAC_MPC','ECC'):
        name,col,ls,_=METHOD[key]; t=ret.step.to_numpy(); lo=ret[key+'_min'].to_numpy();hi=ret[key+'_max'].to_numpy();m=ret[key+'_mean'].to_numpy()
        a.fill_between(t,lo,hi,color=col,alpha=.12,lw=0); a.plot(t,m,color=col,ls=ls,lw=1.35 if key=='ECC' else 1.05)
    a.set(ylabel='True return',ylim=(-145,100),yticks=[-100,-50,0,50,100]);guide(a,0,MUTED,REF_DOT)
    for key,color,ls,label in [('own',ORANGE,'-','Predicted opportunity'),('intervention',PURPLE,'--','Replacement')]:
        t=beh.step.to_numpy();b.fill_between(t,beh[key+'_min'].to_numpy(),beh[key+'_max'].to_numpy(),color=color,alpha=.13,lw=0)
        b.plot(t,beh[key+'_mean'].to_numpy(),c=color,ls=ls,lw=1.18,label=label)
    b.set(ylim=(0,80),yticks=[0,20,40,60,80],ylabel='Proposals (%)')
    for ax,show in [(a,False),(b,True)]:
        ax.set(xlim=(0,8000),xticks=[0,2000,4000,6000,8000]);ax.tick_params(labelbottom=show,bottom=show);ygrid(ax)
        ax.axvspan(0,200,color='#B7BDC4',alpha=.24,lw=0,zorder=0)
    b.set_xlabel('Training decisions'); b.legend(loc='lower center',bbox_to_anchor=(.5,1.04),ncol=2,fontsize=6.6,handlelength=1.35,columnspacing=.8)
    h,l=zip(*(method_handle(k) for k in METHOD if k!='geometry_mpc'));legend(fig,h,l,2.55,size=7.2)
    fig.text(.56,1.36/2.71,'(a)',ha='center',va='center');fig.text(.56,.055/2.71,'(b)',ha='center',va='center')
    return fig


def trajectory_pair(data,cases):
    # Same orthographic metric projection for the two panels. Geometry is unchanged from the scene model.
    fig=plt.figure(figsize=(WIDE,2.72)); left=panel(fig,.10,.34,3.25,2.02); right=panel(fig,3.48,.34,3.25,2.02)
    az,el=np.deg2rad([112,28]); view=np.array([np.cos(az)*np.cos(el),np.sin(az)*np.cos(el),np.sin(el)])
    horiz=np.cross([0,0,1],view);horiz/=np.linalg.norm(horiz);basis=np.stack([horiz,np.cross(view,horiz)],axis=1)
    frames={k:pd.read_csv(data/f'case_{k}.csv') for k in ('A','B','B_SAC')}
    p={k:f[['x','y','z']].to_numpy() for k,f in frames.items()}; points=np.concatenate([z@basis for z in p.values()])
    bounds_min=np.minimum(points.min(0),[-7.,-7.])-1.9;bounds_max=np.maximum(points.max(0),[9.,7.])+1.9
    xlim=tuple([np.floor(bounds_min[0]),np.ceil(bounds_max[0])]);ylim=tuple([np.floor(bounds_min[1]),np.ceil(bounds_max[1])])
    phase=np.linspace(0,2*np.pi,144)
    def draw(ax,xyz,**style):ax.plot(*(np.asarray(xyz)@basis).T,**style)
    def target(ax):
        ax.add_patch(plt.Circle((0,0),6,fc='#F5F8F9',ec='#9AA3AA',ls=REF_DASH,lw=.59,zorder=0))
        draw(ax,np.column_stack((6*np.cos(phase),6*np.sin(phase),np.zeros(len(phase)))),c='#B6BDC4',ls=REF_DOT,lw=.48,zorder=1)
        port=-1.5;ring=np.column_stack((np.zeros(len(phase)),np.cos(phase),np.sin(phase)))
        short,long=(ring*np.tan(np.deg2rad(35))*s+np.array([port-s,0,0]) for s in (1.,6.55))
        flap=(long-np.array([port,0,0]))@basis; slopes=flap[:,1]/flap[:,0];i,j=np.argmin(slopes),np.argmax(slopes)
        ax.add_patch(Polygon(np.array([short[i],long[i],long[j],short[j]])@basis,facecolor='#E1ECE3',edgecolor='#90AC98',lw=.46,zorder=1))
        ax.add_patch(Polygon(long@basis,facecolor='#EAF3EB',edgecolor='#78A589',lw=.46,zorder=1))
        draw(ax,short,c='#78A589',lw=.45,zorder=2);draw(ax,[[port,0,0],[-9,0,0]],c=GREEN,lw=.53,ls=REF_DASH,zorder=2)
        half=np.array([.62,.51,.37]);
        for k,shade in enumerate(('#B9C0C5','#AAB6BE','#F0F2F4')):
            n=np.eye(3)[k]*np.sign(view[k])*half[k];l,m=(k+1)%3,(k+2)%3;u,v=np.eye(3)[l]*half[l],np.eye(3)[m]*half[m]
            ax.add_patch(Polygon(np.array([n-u-v,n+u-v,n+u+v,n-u+v])@basis,facecolor=shade,edgecolor=INK,lw=.44,zorder=4))
        draw(ax,[[-.62,0,0],[port,0,0]],c=INK,lw=.67,zorder=4);draw(ax,[[-3.,0,0]],marker='+',ls='',c=GREEN,ms=5,mew=.85,zorder=5)
    def mark(ax,key,t,symbol,offset,color=INK,tag=None):
        times=frames[key].t.to_numpy();xy=p[key][np.argmin(abs(times-t))]@basis
        ax.plot(*xy,marker=symbol,mec=color,mfc='white',mew=.9,ms=4.3,ls='',zorder=8)
        if tag is not None:ax.annotate(tag,xy,xytext=offset,textcoords='offset points',ha='left' if offset[0]>0 else 'right',va='center',fontsize=7.1,color=color,zorder=9,bbox=dict(fc='white',ec='none',alpha=.91,pad=.45))
    for ax in (left,right):target(ax);ax.set(xlim=xlim,ylim=ylim,aspect='equal');ax.set_axis_off()
    t=frames['A'].t.to_numpy()
    for mode,start,end in cases['A']['modes']:
        ix=(t>=start)&(t<=end);draw(left,p['A'][ix],c=MODES[mode][1],lw=1.5,zorder=5)
    mark(left,'A',16,'.',(0,0));mark(left,'A',0,'o',(4,-6),tag='0 s');mark(left,'A',28,'s',(5,5),tag='28 s');mark(left,'A',72,'^',(-4,7),tag='72 s');mark(left,'A',109,'D',(5,-7),tag='109 s')
    draw(right,p['B_SAC'],c=BLUE,ls='--',lw=1.18,zorder=4);draw(right,p['B'],c=ORANGE,lw=1.47,zorder=5)
    mark(right,'B',0,'o',(4,7),ORANGE,'0 s');mark(right,'B',50,'^',(4,6),ORANGE,'50 s');mark(right,'B',86.8,'D',(5,-7),ORANGE,'86.8 s');mark(right,'B_SAC',197.6,'x',(-10,-13),BLUE,'197.6 s')
    left.plot([xlim[0]+1,xlim[0]+6],[ylim[0]+2,ylim[0]+2],c=INK,lw=.75,marker='|',ms=4);left.text(xlim[0]+3.5,ylim[0]+1.4,'5 m',ha='center',va='top',fontsize=7)
    anchor=np.array([xlim[1]-2.8,ylim[1]-2.7]);
    for axis,k,shift in zip(np.eye(3),'xyz',[(-4,2),(-2,-3),(0,4)]):
        end=anchor+1.85*(axis@basis);right.annotate('',end,anchor,arrowprops=dict(arrowstyle='-|>',color=INK,lw=.57,mutation_scale=5,shrinkA=0,shrinkB=0));right.annotate(rf'${k}_{{\mathrm{{T}}}}$',end,xytext=shift,textcoords='offset points',fontsize=7.3,ha='center',va='center')
    left.set_title('Task A',pad=2);right.set_title('Task B',pad=2)
    fig.text(.256,.032,'(a)',ha='center',fontsize=8);fig.text(.751,.032,'(b)',ha='center',fontsize=8)
    legend(fig,[Line2D([],[],c=MODES[m][1],lw=1.35) for m in ('stage','bridge','descent')],[MODES[m][0] for m in ('stage','bridge','descent')],.20,x=.256,size=7.0)
    h,l=zip(*(method_handle(k) for k in ('ECC','SAC_MPC')));legend(fig,h,l,.20,x=.751)
    fig.add_artist(Line2D([.50,.50],[.15,.87],color='#E4E7E9',lw=.55,transform=fig.transFigure))
    return fig


def task_a_summary(data,cases):
    a_case=cases['A']; trace=pd.concat([pd.read_csv(data/f'task_A_trace_{i}.csv') for i in range(3)],ignore_index=True)
    t=trace.t.to_numpy();fig=plt.figure(figsize=(WIDE,3.08));
    # Left 2x2: capture performance. Right 2x2: safety margins and actuator utilization.
    xs=[.45,2.02,3.89,5.47];w=1.26;ys=[1.70,.52];h=.78;axes=[]
    for y in ys:
        for x in xs:
            ax=panel(fig,x,y,w,h);mode_marks(ax,a_case,shading=True);axis_time(ax,112,[0,40,80],y<1);ax.set_xlabel('');axes.append(ax)
    err=[(axes[0],'ep',r'$e_p$ (m)',.25),(axes[1],'ev',r'$e_v$ (m/s)',.05),(axes[4],'eatt_deg',r'$e_{\mathrm{att}}$ (deg)',10),(axes[5],'ew',r'$e_{\omega}$ (rad/s)',.02)]
    for ax,key,title,tol in err:
        val=trace[key].to_numpy();assert (val>0).all();ax.plot(t,val,color=BLUE,lw=1.02);guide(ax,tol,INK);ax.set_yscale('log')
        lo=min(val.min(),tol)*.76;hi=max(val.max(),tol)*1.23;ax.set(ylim=(lo,hi),title=title)
        ax.yaxis.set_major_locator(LogLocator(base=10,numticks=4));ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10));ax.yaxis.set_minor_locator(NullLocator())
    a,b,c,d=axes[2],axes[3],axes[6],axes[7]
    a.plot(t,trace.collision_clearance_m,c=ORANGE,lw=1.02,label='Collision');a.plot(t,trace.union_margin_m,c=GREEN,ls='--',lw=1.02,label='Corridor');guide(a,0,INK);a.set(title='Clearance (m)',ylim=(-.3,14),yticks=[0,5,10]);a.legend(loc='upper right',fontsize=6.6,handlelength=1.3)
    b.plot(t,trace.fov_margin_deg,c=BLUE,lw=1.02);guide(b,0,INK);b.set(title='FOV margin (deg)',ylim=(-2,52),yticks=[0,25,50])
    for key,col,ls,label in [('radial_envelope_margin_m_s',BLUE,'-','Radial'),('total_speed_margin_m_s',PURPLE,'-.','Relative'),('axial_envelope_margin_m_s',GREEN,'--','Axial')]:
        c.plot(t,trace[key],c=col,ls=ls,lw=.96,label=label)
    guide(c,0,INK);c.set(title='Speed margin (m/s)',ylim=(-.02,.57),yticks=[0,.2,.4]);c.legend(loc='upper right',fontsize=6.3,handlelength=1.15,labelspacing=.15)
    # Indicate the first valid inside-region sample; each individual margin is only shown in its valid region.
    inside=trace.loc[trace.total_speed_margin_m_s.notna(),'t'].iloc[0];c.axvline(inside,c=MUTED,ls=REF_DOT,lw=.65)
    d.step(t,trace.force_util,where='mid',c=ORANGE,lw=.91,label='Force');d.step(t,trace.torque_util,where='mid',c=PURPLE,ls='--',lw=.91,label='Torque');guide(d,1,INK);d.set(title='Actuator utilization',ylim=(-.02,1.43),yticks=[0,.5,1]);d.legend(loc='upper right',fontsize=6.5,handlelength=1.15)
    h,l=zip(*[(Patch(fc=MODES[m][2],ec=MODES[m][1],lw=.4),MODES[m][0]) for m in ('stage','bridge','descent')]);legend(fig,[*h,Line2D([],[],c=INK,ls=REF_DASH,lw=.65)],[*l,'Limit'],2.91,size=7.2)
    fig.text(.264,.105,'Time (s)',ha='center',fontsize=7.6);fig.text(.765,.105,'Time (s)',ha='center',fontsize=7.6)
    fig.text(.264,.040,'(a) Capture errors',ha='center',fontsize=7.7);fig.text(.765,.040,'(b) Constraint margins and actuator utilization',ha='center',fontsize=7.7)
    fig.add_artist(Line2D([.518,.518],[.16,.87],color='#E4E7E9',lw=.55,transform=fig.transFigure))
    return fig


def coordination(data,cases):
    a=pd.read_csv(data/'case_A.csv'); c=pd.read_csv(data/'case_C.csv'); q=cases['C']['decision']; dec=cases['A']['decisions']; end=28
    fig=plt.figure(figsize=(WIDE,3.03));
    # A: forecasts use the currently held intent; the second forecast matches the actual event.
    x,w=.48,2.70; f=panel(fig,x,2.38,w,.40); f.set(xlim=(0,30),ylim=(0,2));f.set_axis_off()
    for i,d in enumerate(dec):
        t=d['t'];dt=d['pred'];y=1.50-i*.95
        f.annotate('',xy=(t+dt,y),xytext=(t,y),arrowprops=dict(arrowstyle='-|>',color=PURPLE,lw=.90,mutation_scale=7));f.plot(t,y,'o',c=PURPLE,ms=2.8)
        f.text(t+dt/2,y+.25,f'+{dt:g} s',ha='center',va='bottom',fontsize=7.2,color=PURPLE)
    f.axvline(end,c=INK,lw=.7,ls=REF_DOT);f.text(29.3,1.95,'Entry',ha='right',va='top',fontsize=7,color=INK)
    ax=panel(fig,x,1.69,w,.58);ts=[0,16,end]
    for idx,col,ls,label in [(0,ORANGE,'-',r'$a_{\mathrm{p}}$'),(1,BLUE,'--',r'$a_{\mathrm{z}}$')]:
        vv=[dec[0]['a'][idx],dec[1]['a'][idx],dec[1]['a'][idx]];ax.step(ts,vv,where='post',c=col,ls=ls,lw=1.15,label=label)
    ax.set(ylim=(-1.03,1.03),yticks=[-1,0,1],ylabel='Intent');guide(ax,0,MUTED,REF_DOT);ax.legend(loc='upper right',ncol=2,fontsize=7,handlelength=1.2)
    axp=panel(fig,x,1.02,w,.49);axd=panel(fig,x,.42,w,.41);a0=a[a.t<=end]
    axp.plot(a0.t,a0.phi,c=PURPLE,lw=1.15);axp.set(ylim=(0,180),yticks=[0,90,180],ylabel=r'$\varphi$ (deg)')
    axd.plot(a0.t,a0.delta,c=GREEN,lw=1.15);guide(axd,0,MUTED,REF_DOT);axd.set(ylim=(-20,5),yticks=[-20,-10,0],ylabel=r'$\delta$ (deg)',xlabel='Time (s)')
    for aax in (ax,axp,axd):
        aax.set(xlim=(0,30),xticks=[0,8,16,24,28]);aax.tick_params(labelbottom=aax is axd,bottom=aax is axd);aax.axvline(16,c=MUTED,ls=REF_DOT,lw=.65);aax.axvline(end,c=INK,ls=REF_DOT,lw=.65);ygrid(aax)
    fig.text(.267,2.92/3.03,'Task A: retained proposals',ha='center',fontsize=8.2)
    # C: a true corrected proposal, candidate event predictions, and the realized descent.
    grid=panel(fig,3.99,1.49,2.60,1.24);grid.set(xlim=(-1.25,1.25),ylim=(-1.24,1.24),xticks=[-1,0,1],yticks=[-1,0,1],xlabel=r'$a_{\mathrm{p}}$',ylabel=r'$a_{\mathrm{z}}$')
    grid.set_aspect('equal',adjustable='box');grid.add_patch(plt.Rectangle((-1,-1),2,2,ec='#ADB3B8',fc='none',lw=.6));grid.grid(c='#E3E6E8',lw=.45,ls=REF_DOT)
    for p,z,dt in q['candidates']:
        grid.plot(p,z,'o',ms=4.9,mec=GREEN if dt is not None else MUTED,mfc=GREEN if dt is not None else 'white',mew=.75,zorder=4)
        if dt is not None:grid.annotate(f'{dt:g}',(p,z),xytext=(5,1),textcoords='offset points',fontsize=6.8,ha='left',va='center',color=GREEN)
    p,z=q['a'];ee=q['a_exec'];grid.plot(p,z,'*',c=ORANGE,ms=8,zorder=7);grid.annotate('',ee,(p,z),arrowprops=dict(arrowstyle='-|>',color=ORANGE,lw=1.0,mutation_scale=8,shrinkA=5,shrinkB=6),zorder=6);grid.plot(*ee,'o',mfc='none',mec=ORANGE,ms=10,mew=1.2,zorder=6)
    # Legend placed beside the square axes rather than squeezing it inside.
    h=[Line2D([],[],marker='*',ls='',c=ORANGE,ms=7),Line2D([],[],marker='o',ls='',mfc=GREEN,mec=GREEN,ms=4),Line2D([],[],marker='o',ls='',mfc='white',mec=MUTED,ms=4),Line2D([],[],marker='o',ls='',mfc='none',mec=ORANGE,ms=7)]
    grid.legend(h,['Proposal','Event (s)','No event','Selected'],loc='center left',bbox_to_anchor=(1.22,.47),fontsize=6.6,handletextpad=.3,handlelength=1.0,labelspacing=.5)
    fig.text(.762,2.92/3.03,'Task C: grid replacement at 78 s',ha='center',fontsize=8.2)
    # Use actual two-second samples and the recorded 84 s mode transition.
    resp=panel(fig,3.99,.42,2.60,.57);cc=c[c.t>=78];resp.plot(cc.t,cc.ep,c=BLUE,lw=1.1);resp.axvspan(84,143.8,color=MODES['descent'][2],alpha=.6,lw=0);resp.axvline(84,c=GREEN,ls=REF_DOT,lw=.8);guide(resp,.25,INK)
    resp.set(xlim=(78,146),ylim=(0,max(cc.ep)*1.16),xticks=[80,100,120,140],ylabel=r'$e_p$ (m)',xlabel='Time (s)');ygrid(resp)
    resp.annotate('Descent (+6 s)',(84,float(cc.loc[cc.t==84,'ep'].iloc[0])),xytext=(5,-22),textcoords='offset points',color=GREEN,fontsize=7,ha='left',va='top',arrowprops=dict(arrowstyle='-',color=GREEN,lw=.55));resp.plot(143.8,float(cc.ep.iloc[-1]),'D',mec=ORANGE,mfc='white',ms=4,zorder=5)
    fig.text(.762,1.11/3.03,'Prediction and execution agree at 84 s',ha='center',va='center',fontsize=7.1,color=INK)
    fig.text(.267,.015/3.03,'(a)',ha='center');fig.text(.762,.015/3.03,'(b)',ha='center');fig.add_artist(Line2D([.52,.52],[.12,.94],color='#E4E7E9',lw=.55,transform=fig.transFigure))
    return fig


def last_window(data,cases):
    fig=plt.figure(figsize=(COL,3.02));x,w=.54,2.64;stop=200
    for y,case,key in [(2.45,cases['B'],'ECC'),(2.29,cases['B_SAC'],'SAC_MPC')]:
        ax=panel(fig,x,y,w,.13);mode_strip(ax,case,stop);ax.text(-.025,.5,METHOD[key][0],transform=ax.transAxes,ha='right',va='center',fontsize=6.5,color=METHOD[key][1])
    frames={k:pd.read_csv(data/f'case_{k}.csv') for k in ('B','B_SAC')}
    for f in frames.values():f['rho']=np.linalg.norm(f[['x','y','z']].to_numpy(),axis=1)
    for y,key,label,lim,ticks in [(1.70,'rho',r'$\rho$ (m)',(0,17.5),[0,6,12,18]),(1.05,'psi',r'$\psi$ (deg)',(0,185),[0,90,180]),(.40,'ep',r'$e_p$ (m)',(0,18),[0,6,12,18])]:
        ax=panel(fig,x,y,w,.46);axis_time(ax,stop,[0,40,80,120,160,200],key=='ep');ax.set(ylabel=label,ylim=lim,yticks=ticks)
        for k,m in [('B_SAC','SAC_MPC'),('B','ECC')]:
            f=frames[k];_,col,ls,_=METHOD[m];ax.plot(f.t,f[key],c=col,ls=ls,lw=1.10)
        ax.axvline(cases['B']['decisions'][0]['time_to_pass'],c=PURPLE,ls=REF_DOT,lw=.65,zorder=1);ax.axvline(cases['B']['time'],c=ORANGE,lw=.64,zorder=1);ax.axvline(cases['B']['deadline']-45,c=MUTED,ls=REF_DASH,lw=.7,zorder=1);ax.axvline(cases['B']['deadline'],c=INK,ls=REF_DOT,lw=.7,zorder=1)
        if key=='rho':guide(ax,12,MUTED,REF_DOT);guide(ax,6,GREEN,REF_DASH)
        if key=='psi':guide(ax,35,MUTED,REF_DOT)
        if key=='ep':guide(ax,.25,INK,REF_DASH)
    for t,label,color,ha in [(23.887,'Pass',PURPLE,'center'),(86.8,'Capture',ORANGE,'center'),(152.6,r'$\bar t_{\mathrm{e}}$',MUTED,'center'),(197.6,r'$T_{\mathrm{d}}$',INK,'right')]:
        fig.text((x+t/stop*w)/COL,2.70/3.02,label,ha=ha,va='center',color=color,fontsize=7.1)
    h,l=zip(*(method_handle(k) for k in ('ECC','SAC_MPC')));legend(fig,h,l,2.87,size=7.2)
    return fig


def outcomes(data):
    stats=json.loads((data/'outcomes.json').read_text());fig=plt.figure(figsize=(WIDE,2.61));a=panel(fig,.68,.70,1.48,1.55);b=panel(fig,2.71,.70,1.61,1.55);c=panel(fig,4.86,.70,1.82,1.55)
    colors={'success':'#535F68','timeout':'#DADFDF','unsafe':'#292D31'}
    for i,key in enumerate(METHOD):
        s=stats[key];n=s['n'];start=0;cap=s['events']['success'];share=100*cap/n
        for status,color in colors.items():
            amount=100*s['events'].get(status,0)/n;a.barh(i,amount,left=start,height=.43,color=color,lw=0);start+=amount
        a.text(share*.50,i,f'{share:.1f}',ha='center',va='center',color='white',fontsize=7.25)
        unsafe=s['events'].get('unsafe',0)
        if unsafe:a.annotate(str(unsafe),(99.8,i),xytext=(5,0),textcoords='offset points',ha='left',va='center',color=INK,fontsize=6.8,arrowprops=dict(arrowstyle='-',lw=.5,color=INK,shrinkA=1,shrinkB=0),annotation_clip=False)
        if key!='geometry_mpc':a.plot(100*np.asarray(s['seed'])/192,np.full(3,i+.28),marker='o',ls='',mfc='white',mec=INK,mew=.6,ms=2.85,clip_on=False)
        times=pd.read_csv(data/f'capture_{key}.csv').time_s.to_numpy();assert len(times)==cap and np.all(np.diff(times)>=0)
        t=np.r_[0,times,200];frac=np.r_[0,100*np.arange(1,cap+1)/n,100*cap/n];_,col,ls,_=METHOD[key];b.step(t,frac,where='post',c=col,ls=ls,lw=1.40 if key=='ECC' else 1.04)
        c.bxp([s['box']],positions=[i],widths=.56,patch_artist=True,showfliers=True,manage_ticks=False,medianprops=dict(color=INK,lw=.85),boxprops=dict(facecolor=mpl.colors.to_rgba(col,.15),edgecolor=col,lw=.83),capprops=dict(color=col,lw=.65),whiskerprops=dict(color=col,lw=.65),flierprops=dict(marker='.',markersize=2.2,markerfacecolor=col,markeredgecolor=col,markeredgewidth=.22))
    a.set(xlim=(0,100),ylim=(3.48,-.49),xticks=[0,25,50,75,100],xlabel='Share of tasks (%)',yticks=range(4),yticklabels=[v[0] for v in METHOD.values()]);a.tick_params(axis='y',length=0,pad=3);a.spines['left'].set_visible(False)
    b.set(xlim=(60,200),ylim=(0,100),xticks=[60,100,140,180,200],yticks=[0,25,50,75,100],xlabel='Time (s)',ylabel='Captured tasks (%)');ygrid(b)
    h,l=zip(*(method_handle(k) for k in METHOD));b.legend(h,l,loc='upper left',fontsize=6.55,labelspacing=.24)
    c.set(xlim=(-.54,3.54),ylim=(0,3.2),yticks=[0,1,2,3],xticks=range(4),xticklabels=[f'{METHOD[k][0]}\n(n={stats[k]["events"]["success"]})' for k in METHOD],ylabel=r'$\Delta v$ (m/s)');c.tick_params(axis='x',pad=3,labelsize=6.35);ygrid(c);guide(c,3,INK,REF_DASH);c.text(3.42,3.04,'Budget',ha='right',va='bottom',fontsize=6.8)
    for xx,title in [(1.42,'(a) Task outcomes'),(3.52,'(b) Cumulative captures'),(5.79,'(c) Captured-task velocity increment')]:fig.text(xx/WIDE,.07/2.61,title,ha='center',va='center',fontsize=7.4)
    legend(fig,[Patch(fc=colors[k]) for k in colors]+[Line2D([],[],marker='o',ls='',mfc='white',mec=INK,mew=.60,ms=3.2)],['Capture','Timeout','Unsafe','Individual run'],2.47,size=7.1)
    return fig


def conditions(data):
    d=json.loads((data/'conditions.json').read_text());fig=plt.figure(figsize=(COL,3.47));a=panel(fig,.48,2.36,2.71,.67);b=panel(fig,.48,1.38,2.71,.67);c=panel(fig,.48,.39,2.71,.66)
    def values(rows):
        m=np.array([100*r['capture']/r['n'] for r in rows]);lo=np.array([min(100*x/y for x,y in r['seed']) for r in rows]);hi=np.array([max(100*x/y for x,y in r['seed']) for r in rows]);return m,m-lo,hi-m
    for key in ('ECC','SAC_MPC'):
        _,col,ls,sym=METHOD[key];sgn=-1 if key=='ECC' else 1
        for ax,kind,x,offset in [(a,'deadline',[147.5,162.5,177.5,192.5],.35),(b,'spin',[1.65,1.95,2.25,2.55,2.85,3.15],.008)]:
            m,lo,hi=values(d[key][kind]);ax.errorbar(np.array(x)+sgn*offset,m,yerr=[lo,hi],c=col,ls=ls,lw=1.05,elinewidth=.65,capsize=2.0,capthick=.65,mfc=col if key=='ECC' else 'white',mec=col,mew=.85,marker=sym,ms=3.5,zorder=4)
        m,lo,hi=values(d[key]['nutation']);xx=np.arange(2)+sgn*.14;c.bar(xx,m,width=.25,fc=mpl.colors.to_rgba(col,.78 if key=='ECC' else .15),ec=col,lw=.65,hatch=None if key=='ECC' else '///',zorder=2);c.errorbar(xx,m,yerr=[lo,hi],ecolor=INK,ls='',lw=.65,capsize=2,capthick=.65,zorder=4)
    for ax in (a,b,c):ax.set(ylim=(0,106),yticks=[0,50,100]);ygrid(ax)
    a.set(xlim=(140,200),xticks=[140,155,170,185,200],xlabel=r'(a) Deadline $T_{\mathrm{d}}$ (s)')
    b.axvspan(1.5,2.1,color=OUTSIDE,lw=0,zorder=0);b.axvspan(2.7,3.3,color=OUTSIDE,lw=0,zorder=0);b.set(xlim=(1.5,3.3),xticks=[1.5,1.8,2.1,2.4,2.7,3.0,3.3],xlabel=r'(b) Spin rate $\Omega$ (deg/s)',ylabel='Capture rate (%)')
    c.axvspan(.5,1.48,color=OUTSIDE,lw=0,zorder=0);c.set(xlim=(-.48,1.48),xticks=[0,1],xticklabels=['10–20°','20–40°'],xlabel='(c) Spin-axis offset')
    h,l=zip(*(method_handle(k) for k in ('ECC','SAC_MPC')));legend(fig,[*h,Patch(fc=OUTSIDE,ec='#CDD2D7',lw=.45)],[*l,'Out-of-distribution test'],3.27,size=7.0)
    return fig


def main():
    src=Path(__file__).resolve().parent;ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--data',type=Path,default=src.parent/'data'/'final');ap.add_argument('--out',type=Path,default=src.parent);args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    cases=json.loads((args.data/'cases.json').read_text());makers=[('fig_res_learn',training,(args.data,)),('fig_res_paths',trajectory_pair,(args.data,cases)),('fig_res_taskA',task_a_summary,(args.data,cases)),('fig_res_mech',coordination,(args.data,cases)),('fig_res_last',last_window,(args.data,cases)),('fig_res_outcome',outcomes,(args.data,)),('fig_res_cond',conditions,(args.data,))]
    for name,fn,par in makers:
        fig=fn(*par);fig.savefig(args.out/(name+'.pdf'),metadata={'CreationDate':None,'ModDate':None});print(name,fig.get_size_inches());plt.close(fig)
if __name__=='__main__':main()
