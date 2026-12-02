"""Draw Figure 1 schematics, example-session panels and population summaries."""

from spatial_manifolds.common.config import file_path as _configured_file


def block_2():
    """Draw the layered cognitive-map schematic."""
    global ANCH_COLOR, C, CA, CB, CMAP_X, CMAP_Y, CUES, C_BOUND, C_CELL, D, DZ, FEAT, FEATCOL, LAYERS, LIFT, LinearSegmentedColormap, N, NONANCH_COLOR, Normalize, OBJS, S, SAL, T, T2, X, Y, Z, Z0, Z2d, ZMAP, ZW, Zc, Zmap, _, _CM, _dark, _objs, _paths, all_borders, ax, b, blend, border_cell, cm, cone, cue_cell, cx, cy, cylinder, d, e, f, fig, frame, g, g_, gauss, grid_cell, hetero, i, j, matplotlib, mono, name, np, ovc, ox, oy, p, plane, plt, q, r, rng, sp, sys, t, th, u, v, warnings, x, xs, y, ys, z, z0, z1, zc
    """Figure 1A — layered view of how a cognitive map is assembled and registered.

    Bottom: the cell-type representations that carry environmental features.
    Middle: the high-dimensional map they compose, as a surface whose peaks mark
            salient features.
    Top:    the world those features belong to.
    """

    from spatial_manifolds.common import paths as _paths
    import sys, warnings, numpy as np
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize, LinearSegmentedColormap
    from spatial_manifolds.anchoring.classifier import ANCH_COLOR, NONANCH_COLOR
    plt.rcParams['font.family']='Arial'

    N=64
    g=np.linspace(-1,1,N); X,Y=np.meshgrid(g,g)
    def gauss(cx,cy,s): return np.exp(-((X-cx)**2+(Y-cy)**2)/(2*s**2))

    # ── the world: two objects, two wall cues ────────────────────────────────────
    OBJS=[(-0.72,-0.55,'o'),(0.68,0.30,'^')]
    CUES=[(-1.0,0.35),(1.0,-0.45)]

    # ── cell-type layers ─────────────────────────────────────────────────────────
    def grid_cell():
        sp,th=0.5,np.deg2rad(12); Z=np.zeros_like(X)
        for i in range(-4,5):
            for j in range(-4,5):
                x=sp*(i+0.5*j); y=sp*(np.sqrt(3)/2)*j
                Z+=gauss(x*np.cos(th)-y*np.sin(th), x*np.sin(th)+y*np.cos(th), .11)
        return Z
    def cue_cell():   return sum(gauss(cx*0.92,cy,.16) for cx,cy in CUES)
    def ovc():        return sum(gauss(ox*0.55,oy*0.55,.21) for ox,oy,_ in OBJS)
    def border_cell():
        # a border cell fires along ONE boundary; use the near edge so it faces the viewer
        return np.exp(-((Y+1)/0.13)**2)
    def all_borders():
        d=np.minimum.reduce([1-X,1+X,1-Y,1+Y]); return np.exp(-(d/0.13)**2)
    def hetero():
        rng=np.random.RandomState(4)
        return sum(gauss(*rng.uniform(-.8,.8,2),rng.uniform(.12,.3)) for _ in range(5))

    C_CELL='#3b3b4f'          # one colour for every cell-type plane: colour in this
                              # figure means feature identity, and that belongs to the map
    def _dark(c,f=0.45):
        r,g_,b=matplotlib.colors.to_rgb(c); return (r*f,g_*f,b*f)
    def mono(c):
        # white -> colour -> darkened colour, so the plane keeps the luminance range
        # a plain white->colour ramp loses (which is why the grey version read better)
        return LinearSegmentedColormap.from_list('m',['white',c,_dark(c)])
    _CM=plt.get_cmap('viridis')      # rate maps in viridis; colour identity stays with the map
    LAYERS=[('grid cells',grid_cell(),_CM),
            ('cue cells',cue_cell(),_CM),
            ('object-vector cells',ovc(),_CM),
            ('border cells',border_cell(),_CM),
            ('heterogeneous spatial cells',hetero(),_CM)]

    # ── the composed map: peaks at salient features, coloured by feature type ────
    # Every salient feature gets its OWN colour, not one colour per feature class:
    # the map's extra dimensionality is that it distinguishes *which* landmark is
    # where, not merely that something is there.
    SAL=[dict(xy=(-0.72,-0.55), kind='obj', c='#c04744', name='object 1'),
         dict(xy=( 0.68, 0.30), kind='obj', c='#7570b3', name='object 2'),
         dict(xy=(-0.92, 0.35), kind='cue', c='#9d5391', name='cue 1'),
         dict(xy=( 0.92,-0.45), kind='cue', c='#1b9e77', name='cue 2')]
    C_BOUND='#e8871e'

    Zmap=0.18*np.ones_like(X)
    for f in SAL: Zmap=Zmap+gauss(*f['xy'],.19)
    Zmap=Zmap+0.30*all_borders()

    FEAT=np.zeros_like(X,dtype=int)                 # 0 background, 1..n features, 99 boundary
    for i,f in enumerate(SAL,1):
        FEAT=np.where(gauss(*f['xy'],.19)>.32, i, FEAT)
    FEAT=np.where((all_borders()>.45)&(FEAT==0),99,FEAT)
    # The floor is not one colour: every location carries its own. Two 1-D colormaps
    # are combined, one running along each axis, and mixed by geometric mean -- a
    # bivariate scheme. Because the two ramps travel different paths through colour
    # space, the pair (x, y) -> colour is effectively injective: no two places in the
    # map share a signature. That is the property a cognitive map needs and a pure
    # salience landscape lacks -- it must say *where* you are, not just that something
    # notable is nearby.
    CMAP_X, CMAP_Y = 'viridis', 'cool'
    u=(X+1)/2.0; v=(Y+1)/2.0
    CA=plt.get_cmap(CMAP_X)(u)[...,:3]
    CB=plt.get_cmap(CMAP_Y)(v)[...,:3]
    blend=np.sqrt(np.clip(CA*CB,0,1))                 # geometric mean keeps it vivid
    blend=1-(1-blend)*0.62                            # lift toward white so peaks dominate
    FEATCOL=np.empty(X.shape+(4,))
    FEATCOL[...,:3]=blend
    FEATCOL[...,3]=1.0
    for i,f in enumerate(SAL,1):
        FEATCOL[FEAT==i]=matplotlib.colors.to_rgba(f['c'])
    FEATCOL[FEAT==99]=matplotlib.colors.to_rgba(C_BOUND)

    fig=plt.figure(figsize=(9.5,10))
    ax=fig.add_subplot(111,projection='3d')
    ax.computed_zorder=False
    ax.set_box_aspect((1,1,1.55))

    def plane(Z2d,z,cmap,alpha=1.0,gamma=.75,zo=1):
        C=cmap(Normalize()(Z2d**gamma))
        C[...,3]=alpha
        ax.plot_surface(X,Y,np.full_like(X,z),facecolors=C,shade=False,
                        rstride=1,cstride=1,linewidth=0,antialiased=False,zorder=zo)
    def frame(z,c='0.45',lw=1.0,alpha=1.0,zo=8):
        e=np.array([-1,1,1,-1,-1]); f=np.array([-1,-1,1,1,-1])
        ax.plot(e,f,np.full(5,z),color=c,lw=lw,alpha=alpha,zorder=zo)

    Z0,DZ=0,0.55
    for i,(name,Z2d,cm) in enumerate(LAYERS):
        z=Z0+i*DZ
        plane(Z2d,z,cm,alpha=.93,zo=2+i)      # no frame: see note in the markdown
        ax.text(-1.18,-1.02,z,name,fontsize=8,color='0.35',ha='right',va='center',zorder=40)

    ZMAP=Z0+len(LAYERS)*DZ+1.15
    ax.plot_surface(X,Y,ZMAP+Zmap*0.85,facecolors=FEATCOL,shade=True,rstride=1,cstride=1,
                    linewidth=0,antialiased=True,zorder=12)
    ax.text(-1.18,-1.02,ZMAP+.35,'cognitive map\n(composed representation)',fontsize=8.5,
            color='0.2',ha='right',va='center',zorder=40)

    ZW=ZMAP+2.35

    def cylinder(cx,cy,z0,r=.13,h=.42,c='#c04744',n=40):
        th=np.linspace(0,2*np.pi,n); zc=np.linspace(z0,z0+h,2)
        T,Zc=np.meshgrid(th,zc)
        ax.plot_surface(cx+r*np.cos(T),cy+r*np.sin(T),Zc,color=c,alpha=.95,
                        shade=True,linewidth=0,antialiased=True,zorder=35)
        d=np.linspace(0,r,6); D,T2=np.meshgrid(d,th)
        ax.plot_surface(cx+D*np.cos(T2),cy+D*np.sin(T2),np.full_like(D,z0+h),
                        color=c,alpha=.95,shade=True,linewidth=0,zorder=36)

    def cone(cx,cy,z0,r=.15,h=.45,c='#7570b3',n=40):
        th=np.linspace(0,2*np.pi,n); t=np.linspace(0,1,2)
        T,S=np.meshgrid(th,t)
        ax.plot_surface(cx+r*(1-S)*np.cos(T),cy+r*(1-S)*np.sin(T),z0+h*S,
                        color=c,alpha=.95,shade=True,linewidth=0,antialiased=True,zorder=35)

    # Draw the plane, its frame, wall cues and boundaries FIRST, then stand the objects
    # on top with a small vertical lift. matplotlib's 3D depth sorting is per-artist,
    # not per-pixel, so an object whose base sits exactly at the plane's z gets sliced
    # by the frame lines drawn at that same z; lifting it clear resolves the ambiguity.
    frame(ZW,'0.25',1.8,zo=20)
    for f in [q for q in SAL if q['kind']=='cue']:
        cx,cy=f['xy']
        ax.plot([cx,cx],[cy-.3,cy+.3],[ZW,ZW],color=f['c'],lw=4,solid_capstyle='butt',zorder=21)
    for xs,ys in (((-1,1),(-1,-1)),((-1,1),(1,1)),((-1,-1),(-1,1)),((1,1),(-1,1))):
        ax.plot(xs,ys,[ZW,ZW],color=C_BOUND,lw=2.2,alpha=.8,zorder=20)
    ax.scatter([-0.1],[-0.05],[ZW+.02],s=60,color='k',zorder=24)

    LIFT=0.10
    _objs=[q for q in SAL if q['kind']=='obj']
    cylinder(*_objs[0]['xy'],ZW+LIFT,c=_objs[0]['c'])
    cone(*_objs[1]['xy'],ZW+LIFT,c=_objs[1]['c'])
    ax.text(-1.18,-1.02,ZW,'the world',fontsize=9.5,color='0.15',ha='right',va='center',zorder=40)

    for z0,z1 in ((Z0+(len(LAYERS)-1)*DZ, ZMAP-.05),(ZMAP+1.0, ZW-.08)):
        ax.plot([1.28,1.28],[0,0],[z0+.12,z1],color='0.6',lw=1.0,zorder=40)
        ax.plot([1.28],[0],[z1],marker='^',color='0.6',ms=5,zorder=40)
    ax.text(1.55,0,(Z0+(len(LAYERS)-1)*DZ+ZMAP)/2,'compose',fontsize=7.5,color='0.45',rotation=90,va='center')
    ax.text(1.55,0,(ZMAP+1.0+ZW)/2,'register\n(anchoring)',fontsize=7.5,color='0.45',rotation=90,va='center')

    ax.set_xlim(-1.15,1.15); ax.set_ylim(-1.15,1.15); ax.set_zlim(Z0-.3,ZW+.85)
    ax.view_init(elev=22,azim=-58); ax.set_axis_off()
    ax.set_title('A cognitive map is composed from feature representations,\nthen registered to the world',
                 fontsize=12,pad=-30)

    p=str(_paths.WORK_ROOT) + _configured_file("fig1a_stack_pdf")
    plt.savefig(p,dpi=200,bbox_inches='tight'); print('saved',p)


def block_4():
    """Draw the aligned linear-track schematic."""
    global BOX, C_BOUND, C_CUE, C_GOAL, LAYERS, RZ, Rectangle, TL, _paths, ax, c, fig, gauss, gs, hi, i, lo, m, matplotlib, name, np, p, plt, prof, s, s_, sys, track, vir, warnings, x, x0, xx
    """1D companion to the stack figure: the same argument on the virtual linear track.

    Drawn as aligned panels rather than a 3D stack. In 2D the layers are planes and a
    3D exploded view reads naturally; in 1D they are curves, and stacking curves in 3D
    buries them behind one another. Sharing a single position axis instead makes the
    thing that matters legible: which feature of the track each peak corresponds to.
    """

    from spatial_manifolds.common import paths as _paths
    import sys, warnings, numpy as np
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    plt.rcParams['font.family']='Arial'

    TL=200.0; BOX=30.0; RZ=(90.0,110.0)
    x=np.linspace(0,TL,600)
    def gauss(mu,s): return np.exp(-0.5*((x-mu)/s)**2)
    C_GOAL,C_BOUND,C_CUE='#c04744','#e8871e','#9d5391'
    vir=plt.get_cmap('viridis')

    LAYERS=[('grid cell',      0.10+sum(gauss(p,7) for p in np.arange(12,TL,47))),
            ('cue cell',       0.08+gauss(100,9)),
            ('reward-zone cell',0.08+gauss(104,7)),
            ('ramp cell',      0.06+0.95*np.clip((x-BOX)/(RZ[0]-BOX),0,1)),
            ('border cell',    0.06+gauss(BOX,7)+gauss(TL-BOX,7))]

    fig=plt.figure(figsize=(7.6,8.2))
    gs=fig.add_gridspec(8,1,height_ratios=[.42,.42,.22,1.25,.22]+[.62]*3,hspace=.0)

    def track(ax,cued,label):
        ax.add_patch(Rectangle((0,0),TL,1,color='0.82',lw=0))
        for x0 in (0,TL-BOX):
            ax.add_patch(Rectangle((x0,0),BOX,1,color='0.45',lw=0))
            ax.add_patch(Rectangle((x0,0),BOX,.16,color=C_BOUND,lw=0))
        ax.add_patch(Rectangle((RZ[0],0),RZ[1]-RZ[0],1,color=C_GOAL,alpha=1 if cued else .28,lw=0))
        if cued:
            for xx in np.arange(RZ[0]+1,RZ[1],3.0):
                ax.add_patch(Rectangle((xx,0),1.2,1,color=C_CUE,lw=0))
        ax.set_xlim(0,TL); ax.set_ylim(0,1); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_visible(False)
        ax.set_ylabel(label,rotation=0,ha='right',va='center',fontsize=8.5,labelpad=8)

    track(fig.add_subplot(gs[0]),True ,'cued\ntrials')
    track(fig.add_subplot(gs[1]),False,'uncued\ntrials')
    ax=fig.add_subplot(gs[2]); ax.axis('off')
    ax.annotate('',xy=(.5,0),xytext=(.5,1),xycoords='axes fraction',
                arrowprops=dict(arrowstyle='-|>',color='0.5',lw=1.2))
    ax.text(.53,.5,'registered to',fontsize=7.5,color='0.45',transform=ax.transAxes,va='center')

    # composed map: one curve, coloured by which feature each part of it represents
    ax=fig.add_subplot(gs[3])
    m=0.10+gauss(100,10)+0.55*gauss(BOX,9)+0.55*gauss(TL-BOX,9); m/=m.max()
    ax.plot(x,m,color='0.25',lw=1.2,zorder=4)
    for lo,hi,c in ((0,BOX+14,C_BOUND),(RZ[0]-16,RZ[1]+16,C_GOAL),(TL-BOX-14,TL,C_BOUND)):
        s_=(x>=lo)&(x<=hi)
        ax.fill_between(x[s_],0,m[s_],color=c,alpha=.85,linewidth=0,edgecolor='none',zorder=3)
    ax.fill_between(x,0,m,color='#cfd8dc',alpha=.9,linewidth=0,edgecolor='none',zorder=2)
    ax.set_xlim(0,TL); ax.set_ylim(0,1.12); ax.set_xticks([]); ax.set_yticks([])
    ax.spines['bottom'].set_visible(False)
    ax.set_ylabel('cognitive map\n(composed)',rotation=0,ha='right',va='center',fontsize=8.5,labelpad=8)
    ax.spines[['top','right','left']].set_visible(False)

    ax=fig.add_subplot(gs[4]); ax.axis('off')
    ax.annotate('',xy=(.5,1),xytext=(.5,0),xycoords='axes fraction',
                arrowprops=dict(arrowstyle='-|>',color='0.5',lw=1.2))
    ax.text(.53,.5,'composed from',fontsize=7.5,color='0.45',transform=ax.transAxes,va='center')

    for i,(name,prof) in enumerate(LAYERS[:3]):
        ax=fig.add_subplot(gs[5+i])
        p=prof/prof.max()
        ax.fill_between(x,0,p,color=vir(0.22+0.6*i/3),alpha=.9,linewidth=0,edgecolor='none')
        ax.axvspan(*RZ,color='0.85',alpha=.5,lw=0,zorder=0)
        ax.set_xlim(0,TL); ax.set_ylim(0,1.1); ax.set_yticks([])
        ax.set_ylabel(name,rotation=0,ha='right',va='center',fontsize=8,labelpad=8)
        ax.spines[['top','right','left','bottom']].set_visible(False)
        if i<2: ax.set_xticks([])
        else: ax.set_xlabel('Position on track (cm)',fontsize=9)
    fig.text(.985,.145,'…and two more cell types\n(ramp, border) not shown',
             fontsize=6.5,color='0.5',ha='right')
    fig.suptitle('On the linear track the goal is the only landmark —\n'
                 'and on uncued trials nothing marks it',fontsize=12,y=.955)
    p=str(_paths.WORK_ROOT) + _configured_file("fig1b_stack_1d_pdf")
    plt.savefig(p,dpi=200,bbox_inches='tight'); print('saved',p)


def block_6():
    """Draw the compact linear-track schematic."""
    global BOX, CELLS, C_BOUND, C_CUE, C_GOAL, H, RZ, Rectangle, STEP, TL, Y, YMAP, _p, _paths, ax, c, cued, fig, gauss, hi, i, k, lab, lo, m, name, np, p, plt, prof, s, s_, trace, vir, x, x0, xx
    """1B alternative — the linear track as a single flat axes.

    Same content as the panel version, drawn as offset traces on one set of axes
    instead of stacked subplots. No 3D projection anywhere: every element is a 2-D
    patch or line, positioned by an explicit vertical offset. This keeps all five
    cell types visible without the subplot machinery, and makes the vertical
    correspondence between a peak and a track feature a straight read down the page.
    """

    from spatial_manifolds.common import paths as _paths
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    plt.rcParams['font.family'] = 'Arial'

    TL, BOX, RZ = 200.0, 30.0, (90.0, 110.0)
    x = np.linspace(0, TL, 800)
    def gauss(mu, s): return np.exp(-0.5 * ((x - mu) / s) ** 2)
    C_GOAL, C_BOUND, C_CUE = '#c04744', '#e8871e', '#9d5391'
    vir = plt.get_cmap('viridis')

    CELLS = [('border cell',     0.04 + gauss(BOX, 7) + gauss(TL - BOX, 7)),
             ('ramp cell',       0.04 + 0.95 * np.clip((x - BOX) / (RZ[0] - BOX), 0, 1)
                                 * np.where(x > RZ[1], np.exp(-(x - RZ[1]) / 18.0), 1.0)),
             ('reward-zone cell',0.04 + gauss(104, 7)),
             ('cue cell',        0.04 + gauss(100, 9)),
             ('grid cell',       0.04 + sum(gauss(p, 7) for p in np.arange(12, TL, 47)))]

    fig, ax = plt.subplots(figsize=(7.8, 6.4))
    STEP, H = 1.0, 0.82        # vertical spacing between traces, and trace height

    def trace(y0, prof, color, label, alpha=.92):
        p = prof / prof.max() * H
        ax.fill_between(x, y0, y0 + p, color=color, alpha=alpha, linewidth=0, edgecolor='none')
        ax.plot(x, y0 + p, color='0.3', lw=.7)
        ax.text(-6, y0 + .18, label, ha='right', va='center', fontsize=8.5, color='0.3')

    for i, (name, prof) in enumerate(CELLS):
        trace(i * STEP, prof, vir(0.18 + 0.62 * i / len(CELLS)), name)

    # the composed map, coloured by which feature each part of it represents
    YMAP = len(CELLS) * STEP + 0.55
    m = 0.10 + gauss(100, 10) + 0.55 * gauss(BOX, 9) + 0.55 * gauss(TL - BOX, 9)
    m = m / m.max() * H
    ax.fill_between(x, YMAP, YMAP + m, color='#cfd8dc', alpha=.95, linewidth=0, edgecolor='none')
    for lo, hi, c in ((0, BOX + 14, C_BOUND), (RZ[0] - 16, RZ[1] + 16, C_GOAL),
                      (TL - BOX - 14, TL, C_BOUND)):
        s_ = (x >= lo) & (x <= hi)
        ax.fill_between(x[s_], YMAP, YMAP + m[s_], color=c, alpha=.9, linewidth=0, edgecolor='none')
    ax.plot(x, YMAP + m, color='0.25', lw=1.1)
    ax.text(-6, YMAP + .3, 'cognitive map\n(composed)', ha='right', va='center',
            fontsize=9, color='0.15')

    # the track itself, cued and uncued
    for k, (lab, cued) in enumerate((('uncued trials', False), ('cued trials', True))):
        Y = YMAP + 1.15 + k * 0.42
        ax.add_patch(Rectangle((0, Y), TL, .3, color='0.85', lw=0))
        for x0 in (0, TL - BOX):
            ax.add_patch(Rectangle((x0, Y), BOX, .3, color='0.45', lw=0))
            ax.add_patch(Rectangle((x0, Y), BOX, .06, color=C_BOUND, lw=0))
        ax.add_patch(Rectangle((RZ[0], Y), RZ[1] - RZ[0], .3,
                               color=C_GOAL, alpha=1 if cued else .3, lw=0))
        if cued:
            for xx in np.arange(RZ[0] + 1, RZ[1], 3.0):
                ax.add_patch(Rectangle((xx, Y), 1.2, .3, color=C_CUE, lw=0))
        ax.text(-6, Y + .15, lab, ha='right', va='center', fontsize=9, color='0.15')
        ax.text(TL + 4, Y + .15, 'goal marked' if cued else 'goal must be inferred',
                fontsize=7.5, color=C_CUE if cued else '0.5', va='center')

    ax.annotate('', xy=(TL * .5, YMAP - .06), xytext=(TL * .5, YMAP - .42),
                arrowprops=dict(arrowstyle='-|>', color='0.5', lw=1.2))
    ax.text(TL * .5 + 4, YMAP - .24, 'composed from', fontsize=7.5, color='0.45', va='center')
    ax.annotate('', xy=(TL * .5, YMAP + 1.08), xytext=(TL * .5, YMAP + H + .1),
                arrowprops=dict(arrowstyle='-|>', color='0.5', lw=1.2))
    ax.text(TL * .5 + 4, YMAP + 1.0, 'registered to', fontsize=7.5, color='0.45', va='center')

    ax.axvspan(RZ[0], RZ[1], color='0.9', alpha=.45, zorder=0, lw=0)
    ax.set_xlim(-4, TL + 4); ax.set_ylim(-.25, YMAP + 2.0)
    ax.set_yticks([]); ax.set_xlabel('Position on track (cm)', fontsize=10)
    ax.set_xticks([0, 50, 100, 150, 200])
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(axis='x', length=3)
    ax.set_title('On the linear track the goal is the only landmark —\n'
                 'and on uncued trials nothing marks it', fontsize=12, pad=12)
    plt.tight_layout()
    _p = (str(_paths.WORK_ROOT) + _configured_file("fig1b_track_flat_pdf"))
    plt.savefig(_p, dpi=200, bbox_inches='tight'); print('saved', _p)


def block_18():
    """Draw example-session rate maps, behaviour and population state."""
    global A, ANCH_COLOR, BLACK_BOX, BS, BoundaryNorm, CIDS, CLS, CUED_C, DAY, EX, EXAMPLES, FIG, FIGPATH, FIRST_EXAMPLE, H, HR, L, Lc, ListedColormap, M, MAJOR_FILT, MAPS, MIN_CELLS, MIN_N, MOUSE, NBIN, NONANCH_COLOR, NT, PC, PCs, RATE_CMAP, REGION_PREFIX, RZ, RZ_COLOR, Rectangle, SIGMA, SOURCE_PATH, STOP_SPEED, T0, TA_CMAP, TA_NORM, TL, TRANSITIONS, TRIAL_TICKS, U, UNCUED_C, Vt, _, _CH, _FIGDIR, _Lr, _blocks, _bounds, _f, _frac, _g, _gap, _lk, _nl, _nv, _ord_l, _ord_v, _paths, _sd, _sess, _sp, _st, _sys, _tt, _varies, _x0, _x1, _ytop, a, agree, ax, axes, axl, axp, axr, b, beh, bp, c, cand, cax, cc, ci, clip_trials, clusters, col, cols, cp, cued, dt, dy, e, ensure_trial_table, ephys_window, fig, frac, frac_follow, g, g1, g2, glob, i, ids, j, json, k, k0, k1, keep, kept, keys, kind, l, lab, labs, load, load_vr, m, maps, matplotlib, median_filter, missing, mo, moving, n_tr, name, nap, nm, np, ok, order, orig, os, out, outer, p, p_adi, pc1_score, pc1_var, pd, plt, population_anchoring, pt, r, re, rng, roc_auc_score, rolling, rows, sem, session_ratemaps, smooth_map, smooth_nanaware, sn, sp, spatial_cell_ids, st, star, stop_raster, stops, sv, sys, t, tb, tc, tn, tn_, track_schematic, trav, trial_cluster_labels, trials, trials_all, tt, u, v, vmax, vr_paths, warnings, wilcoxon, x, x0, x1, xs, y, yy
    """Figure 1 composite, version 2: rate maps promoted to the top row.

    Row 1  stops on cued and uncued trials, the legend (with the rate-map colour
           scale), then three example units as trial x position rate maps. All five
           panels share the trial axis.
    Row 2  the MEC population anchoring state with its own legend, then the hit rate
           by trial type and state, and the anchoring dependence index.

    Nested gridspecs: the two rows hold different numbers of panels, and a single
    flat grid cannot express that without spacer columns that fight each other.

    Session loading and analysis helpers are imported from
    spatial_manifolds.data.session.
    """

    from spatial_manifolds.common import paths as _paths
    import json, os, sys, warnings
    import numpy as np, pandas as pd
    warnings.filterwarnings('ignore')
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.patches import Rectangle
    import pynapple as nap
    from scipy.stats import wilcoxon
    from sklearn.metrics import roc_auc_score

    pass
    from spatial_manifolds.data.session import CUED_C, NBIN, RZ, TL, UNCUED_C, clip_trials, load_vr, spatial_cell_ids, stop_raster, trial_cluster_labels, vr_paths
    from spatial_manifolds.anchoring.classifier import ANCH_COLOR
    from spatial_manifolds.anchoring.classifier import NONANCH_COLOR
    from matplotlib.patches import Rectangle
    import pynapple as nap
    import numpy as np
    import os
    import pandas as pd
    import matplotlib.pyplot as plt
    import warnings
    from spatial_manifolds.anchoring.classifier import trial_cluster_labels, smooth_nanaware

    FIG = str(_paths.WORK_ROOT)
    # Rate-map colormap, so a bone version can be produced without editing this function.
    # Figure 2 reads the same choice from FIG2_CMAP; the two must be kept in step,
    # since they show the same kind of trial x position rate map.
    RATE_CMAP = os.environ.get('FIG1_CMAP', 'viridis')
    # Example session. M26 D18 was the original choice but is the single most extreme
    # session in the dataset -- 70% of its cells lock to the population state against
    # a median of 27% across the 46 qualifying sessions -- so it cannot be presented
    # as typical. Consult the candidate sheet for sessions nearer the median.
    MOUSE, DAY = 26, 18      # any session from the candidate sheet
    SIGMA = 2.0          # rate-map smoothing, position bins (4 cm)
    EXAMPLES = None              # e.g. [154, 109, 139]; None picks by agreement
    FIRST_EXAMPLE = 202          # shown first when EXAMPLES is None
    RZ_COLOR = '#d8e4d0'         # reward-zone shading
    # Swap the cued/uncued colours imported from spatial_manifolds.data.session.
    CUED_C, UNCUED_C = UNCUED_C, CUED_C
    TA_CMAP = ListedColormap([NONANCH_COLOR, ANCH_COLOR])
    TA_NORM = BoundaryNorm([-0.5, 0.5, 1.5], TA_CMAP.N)


    def smooth_map(M, sigma=SIGMA):
        """NaN-aware smoothing along POSITION only, per trial.

        Never across trials: the trial axis is where the anchoring banding lives, and
        smoothing it would manufacture the structure the figure is meant to show.
        """
        return np.array([smooth_nanaware(r, sigma=sigma) for r in M])


    def session_ratemaps(mouse, day):
        """Per-cell trial x position rate maps and anchoring labels, clipped."""
        bp, cp = vr_paths(mouse, day)
        beh = nap.load_file(bp); clusters = nap.load_file(cp)
        trials_all = beh['trials'].as_dataframe()
        trials, orig = clip_trials(trials_all, clusters)
        keep = np.isin(trials_all.number.values.astype(int), orig)
        tn, trav = beh['trial_number'], beh['travel']
        dt = trav - (float(np.asarray(tn.values)[0]) - 1) * TL
        moving = beh['S'].threshold(3.0, method='above').time_support
        n_tr = len(trials_all)
        ids = spatial_cell_ids(mouse, day, clusters)   # MEC only
        tc = nap.compute_1d_tuning_curves(clusters[ids], dt, nb_bins=n_tr * NBIN,
                                          minmax=[0, n_tr * TL], ep=moving)
        maps, labs, kept = [], [], []
        for c in ids:
            M = np.asarray(tc[c]).reshape(n_tr, NBIN)[keep]
            lab, _, _, _ = trial_cluster_labels(M)
            if np.isnan(lab).all():
                continue
            maps.append(M); labs.append(lab); kept.append(c)
        return trials, np.array(maps), np.array(labs), np.array(kept)


    # ---------------------------------------------------------------- data
    beh, trials, stops = load_vr(MOUSE, DAY)
    _, MAPS, L, CIDS = session_ratemaps(MOUSE, DAY)
    frac = np.nanmean(L, axis=0)
    Lc = np.nan_to_num(L - np.nanmean(L, axis=1, keepdims=True))
    # Orient PC1 by its correlation with the population anchored fraction. The
    # loadings come from MEAN-CENTRED data, so their sign says which way a cell moves
    # with the component and nothing about its baseline rate; an earlier version
    # compared the top-loading cells' anchored fraction against the population mean,
    # which is a different quantity and flipped the sign whenever those cells happened
    # to sit below average (here 0.486 vs 0.543, giving corr = -0.991 instead of
    # +0.991 -- an inverted colour scale and a reversed cell ordering).
    U, sv, Vt = np.linalg.svd(Lc, full_matrices=False)
    load, pc1_score = U[:, 0], Vt[0]
    if np.corrcoef(pc1_score, np.nan_to_num(frac))[0, 1] < 0:
        load, pc1_score = -load, -pc1_score
    order = np.argsort(load)[::-1]
    pc1_var = float(sv[0] ** 2 / np.sum(sv ** 2))
    T0, NT = 1, int(trials.number.max())
    TRIAL_TICKS = [1] + [t for t in (100, 200, 300, 400) if t <= NT]

    # Major anchoring transitions: changes in the population state after a median
    # filter removes short flickers. Marking every raw state change would cover the
    # rasters in lines -- this session has 11 runs, half of them under 9 trials. An
    # earlier version instead required both neighbouring runs to exceed a length,
    # which silently drops a boundary whenever a long block is interrupted by a brief
    # one, so clear block edges went unmarked. Filtering first keeps the block
    # structure intact.
    from scipy.ndimage import median_filter
    MAJOR_FILT = 9                      # trials; must be odd
    _st = median_filter((frac > .5).astype(float), size=MAJOR_FILT,
                        mode='nearest') > 0.5
    _bounds = list(np.where(np.diff(_st.astype(int)) != 0)[0] + 1)
    TRANSITIONS = [T0 + b for b in _bounds]
    print(f'{len(TRANSITIONS)} major anchoring transitions '
          f'(median filter {MAJOR_FILT} trials): {TRANSITIONS}')
    print(f'M{MOUSE}D{DAY}: {L.shape[0]} cells x {L.shape[1]} trials, {len(stops)} stops')

    # examples: cells whose own anchoring best matches the population state, since
    # those are the ones whose rate maps show the effect the figure is about
    agree = np.array([np.nanmean((l > .5) == (frac > .5)) for l in L])
    if EXAMPLES is not None:
        missing = [u for u in (EXAMPLES or []) if u not in set(CIDS)]
        if missing:
            raise ValueError(
                f'units {missing} are not in the anchoring population for '
                f'M{MOUSE}D{DAY}. With REGION_PREFIX={"ENTm"!r} only MEC cells are '
                f'included -- 202 and 192, for instance, are in VISpl5. Pick from '
                f'fig1_all_units_M{MOUSE}D{DAY}.csv.')
        EX = [int(np.where(CIDS == u)[0][0]) for u in EXAMPLES]
    else:
        cand = np.argsort(agree)[::-1]
        EX = [c for c in cand if np.nanmean(MAPS[c]) > 0.5][:3]
        # cell 202 (non-grid spatial, MEC by the physiological anatomy of Figure S18)
        # is the first example; the other two are still picked by agreement
        if FIRST_EXAMPLE in set(CIDS):
            _f = int(np.where(CIDS == FIRST_EXAMPLE)[0][0])
            EX = [_f] + [e for e in EX if e != _f][:2]
    print('example cells:', [int(CIDS[c]) for c in EX],
          'agreement', np.round(agree[EX], 2),
          '(see fig1_all_units_M26D18.pdf to choose others)')

    # ---------------------------------------------------------------- hit rates
    # Canonical trial table: behaviour joined to the anchoring state over every
    # session that has cached labels. Built on demand if it is not already there, so
    # this cell runs from nothing but the labels -- Figure 1 previously read
    # eye_anchoring_trials.csv, which silently restricted these panels to the 58
    # sessions with eye tracking, a constraint with no scientific content here.
    import sys as _sys
    _FIGDIR = str(_paths.WORK_ROOT)
    from spatial_manifolds.behaviour.trial_table import TABLE, load_trial_table
    if not os.path.exists(TABLE):
        from _execution import execute_script
        execute_script(_paths.REPO_ROOT / "scripts/anchoring/build_trial_table.py")
    H = load_trial_table()
    H['anch'] = H.frac_anch > 0.5
    H['hit'] = (H.perf == 'hit').astype(float)
    MIN_N = 10
    rows = []
    for (mo, dy), g in H.groupby(['mouse', 'day']):
        r = dict(mouse=mo, day=dy)
        ok = True
        for tt, tn_ in (('b', 'cued'), ('nb', 'uncued')):
            for st, sn in ((True, 'A'), (False, 'N')):
                m = (g.ttype == tt) & (g.anch == st)
                if m.sum() < MIN_N:
                    ok = False
                r[f'{tn_}_{sn}'] = g.hit[m].mean() if m.sum() >= MIN_N else np.nan
        # ADI: how much better does the anchoring state predict success when the
        # goal is NOT cued? AUC is used rather than correlation because the two trial
        # types have very different base rates, and AUC is invariant to prevalence.
        for tt, tn_ in (('b', 'cued'), ('nb', 'uncued')):
            m = g.ttype == tt
            y = g.hit[m].values
            x = g.frac_anch[m].values
            v = np.isfinite(x) & np.isfinite(y)
            r[f'auc_{tn_}'] = (roc_auc_score(y[v], x[v])
                               if v.sum() >= 25 and 0 < y[v].mean() < 1 else np.nan)
        if ok:
            rows.append(r)
    HR = pd.DataFrame(rows)
    HR['ADI'] = HR.auc_uncued - HR.auc_cued
    print(f'hit-rate panel: {len(HR)} sessions with >={MIN_N} trials in all four cells')
    print(f'ADI panel: {int(HR.ADI.notna().sum())} sessions with both AUCs')

    # ---------------------------------------------------------------- figure
    # Two empty spacer columns, sized independently: column 3 keeps the hit-rate
    # panel clear of the last rate map (its y label needs the room), and the wider
    # column 5 separates the two quantitative panels. A single global wspace cannot
    # do this -- it moves every gap at once.
    fig = plt.figure(figsize=(12.6, 6.4))          # fits A4 landscape
    outer = fig.add_gridspec(2, 1, height_ratios=[1, 0.92], hspace=.46)
    g1 = outer[0].subgridspec(1, 7, width_ratios=[.95, .95, .62, .90, .90, .90, .62],
                              wspace=.34)
    # Explicit spacer columns rather than one global wspace: the gaps either side of
    # the histogram need to be wide, the hit-rate -> AUC gap narrow, and a single
    # wspace moves all of them together.
    g2 = outer[1].subgridspec(1, 8,
                              width_ratios=[1.38, .38, .30, .90, .30, 1.00, .04, .96],
                              wspace=.30)

    # --- row 1: stop rasters -----------------------------------------------------
    axes = []
    for j, (tt, col, name, cued) in enumerate([('b', CUED_C, 'cued', True),
                                               ('nb', UNCUED_C, 'uncued', False)]):
        ax = fig.add_subplot(g1[j], sharey=axes[0] if axes else None)
        stop_raster(ax, stops, trials, tt, col, '', T0, NT)
        for pt in ax.patches:                       # stop_raster hardcodes the RZ colour
            if matplotlib.colors.to_hex(pt.get_facecolor()) == '#9ecae1':
                pt.set_color(RZ_COLOR)
        for tb in TRANSITIONS:
            ax.axhline(tb, color='0.25', lw=.8, ls='--', zorder=4)
        ax.set_title(f'{name} trials', fontsize=9, color=col, pad=4)
        ax.set_xlabel('Position (cm)', fontsize=8.5)
        ax.set_xticks([0, 100, 200]); ax.tick_params(labelsize=7.5)
        if j == 0:
            ax.set_ylabel('Trial', fontsize=8.5); ax.set_yticks(TRIAL_TICKS)
        else:
            ax.tick_params(labelleft=False, left=False)
        axes.append(ax)

    # --- row 1 col 3: legend -----------------------------------------------------
    axl = fig.add_subplot(g1[2]); axl.axis('off')
    axl.set_xlim(0, 1); axl.set_ylim(0, 1)
    y = .92
    for lab, c, kind in (('cued trial stop', CUED_C, 'dot'),
                         ('uncued trial stop', UNCUED_C, 'dot'),
                         ('reward zone', RZ_COLOR, 'box'),
                         ('black box', '0.9', 'box')):
        if kind == 'dot':
            axl.scatter([.08], [y], s=14, color=c, linewidths=0)
        else:
            axl.add_patch(Rectangle((.03, y - .032), .10, .064, color=c, lw=0))
        axl.text(.19, y, lab, fontsize=7.5, va='center', color='0.2')
        y -= .105
    axl.text(.03, y - .04, f'M{MOUSE} D{DAY}\n{L.shape[0]} MEC spatial cells\n{NT} trials',
             fontsize=7, va='top', color='0.45')

    # --- row 1 col 4: population anchoring --------------------------------------
    ax = fig.add_subplot(g2[0], sharey=axes[0])
    # Cells that never leave one mode are separated to the right of a gap. Their
    # PC1 loading is ~0 by construction -- a constant row contributes nothing to
    # the decomposition -- so ordering by loading buries them mid-raster, where
    # they read as cells that follow weakly rather than as cells that never varied.
    # The gap is NaN columns, which render as figure background.
    _sd = np.nanstd(L, axis=1)
    _varies = _sd > 0
    _ord_v = np.where(_varies)[0][np.argsort(load[_varies])[::-1]]
    _lk = np.where(~_varies)[0]
    _frac = np.array([np.nanmean(L[i]) for i in _lk]) if len(_lk) else np.array([])
    _ord_l = _lk[np.argsort(-_frac)] if len(_lk) else _lk
    _gap = max(2, int(round(.025 * L.shape[0])))
    _blocks = [L[_ord_v]]
    if len(_ord_l):
        _blocks += [np.full((_gap, L.shape[1]), np.nan), L[_ord_l]]
    _Lr = np.vstack(_blocks)
    _nv, _nl = len(_ord_v), len(_ord_l)
    ax.imshow(_Lr.T, aspect='auto', cmap=TA_CMAP, norm=TA_NORM,
              interpolation='nearest', extent=[0, _Lr.shape[0], NT, T0])
    for tb in TRANSITIONS:
        ax.axhline(tb, color='0.15', lw=.9, ls='--', zorder=4)
    if _nl:
        ax.annotate('varies (PC1 order)', (_nv / 2, 1.012),
                    xycoords=('data', 'axes fraction'), ha='center', fontsize=6.2,
                    color='0.3')
        ax.annotate(f'locked ({_nl})', (_Lr.shape[0] - _nl / 2, 1.012),
                    xycoords=('data', 'axes fraction'), ha='center', fontsize=6.2,
                    color='0.3')
    ax.set_xlabel(f'Cell (n={L.shape[0]})', fontsize=8.5)
    ax.set_title('MEC population anchoring', fontsize=9, pad=12)
    # standalone in row 2 now, so it carries its own trial axis rather than
    # borrowing the one on the cued raster above
    ax.set_ylabel('Trial', fontsize=8.5)
    ax.set_yticks(TRIAL_TICKS)
    ax.tick_params(labelsize=7.5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    # --- row 2 cols 1-3: example units ------------------------------------------
    for k, ci in enumerate(EX):
        ax = fig.add_subplot(g1[3 + k], sharey=axes[0])
        M = smooth_map(MAPS[ci])
        vmax = np.nanpercentile(M, 99)
        ax.imshow(M, aspect='auto', cmap=RATE_CMAP, vmin=0, vmax=vmax,
                  interpolation='nearest', extent=[0, TL, NT, T0])
        # state strip on the RIGHT edge, so the banding can be read against it
        for t in range(L.shape[1]):
            ax.add_patch(Rectangle((TL + 4, T0 + t), 9, 1, clip_on=False, lw=0,
                                   color=ANCH_COLOR if L[ci, t] > .5 else NONANCH_COLOR))
        ax.set_xlim(0, TL + 13)
        ax.set_title(f'unit {int(CIDS[ci])}', fontsize=8.5, pad=4)
        ax.set_xlabel('Position (cm)', fontsize=8.5)
        ax.set_xticks([0, 100, 200]); ax.tick_params(labelsize=7.5)
        if k == 0:            # first rate map carries the trial axis for the group
            ax.set_ylabel('Trial', fontsize=8.5)
            ax.set_yticks(TRIAL_TICKS)
            ax.tick_params(labelleft=True, left=True, labelsize=7.5)
        else:
            ax.tick_params(labelleft=False, left=False)
        # left and bottom kept on the rate maps: they carry real position and trial
        # axes, and a frameless image reads as a picture rather than as plotted data
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines['bottom'].set_bounds(0, TL)   # state strip sits beyond the track

    # --- row 2 col 1: PC1 of the label matrix, per trial ------------------------
    # Shares the raster's trial axis. Sign is oriented so positive means anchored,
    # which the SVD does not fix on its own.
    axp = fig.add_subplot(g2[1], sharey=ax)
    axp.fill_betweenx(np.arange(T0, T0 + len(pc1_score)), 0, pc1_score,
                      where=pc1_score >= 0, color=ANCH_COLOR, linewidth=0,
                      edgecolor='none', interpolate=True)
    axp.fill_betweenx(np.arange(T0, T0 + len(pc1_score)), 0, pc1_score,
                      where=pc1_score < 0, color=NONANCH_COLOR, linewidth=0,
                      edgecolor='none', interpolate=True)
    axp.axvline(0, color='0.4', lw=.7)
    for tb in TRANSITIONS:
        axp.axhline(tb, color='0.15', lw=.9, ls='--', zorder=4)
    axp.set_title(f'PC1\n({100*pc1_var:.0f}% var)', fontsize=8, pad=4)
    axp.set_xticks([])
    axp.tick_params(labelleft=False, left=False)
    # no spines at all: the zero line drawn above is the only meaningful
    # reference, and a left spine sits at the most negative score, not at zero
    for _sp in axp.spines.values():
        _sp.set_visible(False)

    # --- row 2 col 3: how many cells follow the population state ----------------
    # Each cell was tested against its OWN circular-shift null, compared to a
    # leave-one-out population state (percell_pc1.py). The null line is therefore the
    # test's false-positive rate, 5%, not a fitted quantity.
    PC = pd.read_csv(str(_paths.DATA_ROOT) + _configured_file('population_state_per_cell_pc1_csv'))
    _sess = set(HR.set_index(['mouse', 'day']).index)          # the same 46 sessions
    PCs = PC[PC.set_index(['mouse', 'day']).index.isin(_sess)]
    frac_follow = PCs.groupby(['mouse', 'day']).cls.apply(lambda v: (v == 'follows').mean())
    ax = fig.add_subplot(g2[3])
    ax.hist(frac_follow.values, bins=np.arange(0, 1.05, 0.05), color=ANCH_COLOR,
            edgecolor='k', linewidth=.6, zorder=2)
    ax.set_xlim(0, 1)
    ax.axvline(0.05, color='0.35', lw=1.2, ls='--', zorder=3)
    _ytop = ax.get_ylim()[1]
    ax.text(0.065, _ytop * .97, 'chance (5%)', fontsize=6.5, color='0.35', va='top')
    ax.set_xticks([0, .25, .5, .75, 1])
    ax.set_xlabel('Fraction of cells locked to the\npopulation anchoring state', fontsize=8)
    ax.set_ylabel('Sessions', fontsize=8.5)
    ax.tick_params(labelsize=7.5)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_title(f'median {frac_follow.median():.2f}  (n={len(frac_follow)})',
                 fontsize=9, pad=4)

    # --- row 1 col 7: state legend and rate-map colour scale --------------------
    axr = fig.add_subplot(g1[6]); axr.axis('off')
    axr.set_xlim(0, 1); axr.set_ylim(0, 1)
    yy = .93
    for lab, cc in (('anchored', ANCH_COLOR), ('non-anchored', NONANCH_COLOR)):
        axr.add_patch(Rectangle((.02, yy - .033), .17, .066, color=cc, lw=0))
        axr.text(.24, yy, lab, fontsize=7.5, va='center', color='0.2')
        yy -= .115
    axr.plot([.02, .19], [yy, yy], color='0.15', lw=.9, ls='--')
    axr.text(.24, yy, 'major anchoring\ntransitions', fontsize=7.5, va='center',
             color='0.2')
    yy -= .20
    # Each rate map is scaled to its OWN 99th percentile, so this bar is normalised
    # firing rate, not a shared absolute rate: unit 138 runs at 20 Hz and unit 153 at
    # 3 Hz, and a common scale would render 153 almost black.
    axr.text(.02, yy + .03, 'firing rate (per cell)', fontsize=7.5, color='0.2',
             va='bottom')
    cax = axr.inset_axes([.02, yy - .075, .78, .055])
    cax.imshow(np.linspace(0, 1, 256)[None, :], aspect='auto', cmap=RATE_CMAP)
    cax.set_xticks([0, 255]); cax.set_xticklabels(['0', 'max'], fontsize=6.5)
    cax.set_yticks([]); cax.tick_params(length=2, pad=1)
    for sp in cax.spines.values():
        sp.set_visible(False)

    # --- row 2 col 4: hit rate by trial type and state --------------------------
    ax = fig.add_subplot(g2[5])
    keys = ['cued_A', 'cued_N', 'uncued_A', 'uncued_N']
    cols = [ANCH_COLOR, NONANCH_COLOR, ANCH_COLOR, NONANCH_COLOR]
    xs = [0, 0.80, 2.1, 2.90]
    rng = np.random.default_rng(0)
    for x, k, c in zip(xs, keys, cols):
        v = HR[k].dropna().values
        sem = v.std(ddof=1) / np.sqrt(len(v))
        ax.bar(x, v.mean(), width=.80, color=c, lw=.9, edgecolor='k', zorder=1)
        ax.errorbar(x, v.mean(), yerr=sem, color='k', lw=1.2, capsize=7,
                    capthick=1.2, zorder=5)
        ax.scatter(x + rng.uniform(-.17, .17, len(v)), v, s=7, color='0.2',
                   alpha=.55, zorder=3, linewidths=0)
    for x0, x1, k0, k1 in ((0, 0.80, 'cued_A', 'cued_N'), (2.1, 2.90, 'uncued_A', 'uncued_N')):
        a, b = HR[k0].values, HR[k1].values
        m = np.isfinite(a) & np.isfinite(b)
        p = wilcoxon(a[m], b[m])[1]
        yy = 1.03
        ax.plot([x0, x0, x1, x1], [yy, yy + .03, yy + .03, yy], color='0.3', lw=.9)
        star = 'n.s.' if p > .05 else ('*' if p > .01 else ('**' if p > .001 else '***'))
        ax.text((x0 + x1) / 2, yy + .045, star, ha='center', fontsize=7.5, color='0.2')
    # chance: each trial's stops shifted rigidly around the track, which keeps
    # their number and spacing and destroys only their alignment to the reward
    # zone (hit_rate_chance.py). It is drawn per trial type because the two differ.
    _CH = pd.read_csv(str(_paths.DATA_ROOT) + _configured_file('population_state_hit_rate_chance_csv_2'))
    _CH = (_CH.groupby(['mouse', 'day', 'ttype']).chance.mean()
           .groupby('ttype').mean())
    for _x0, _x1, _tt in ((0, 0.80, 'b'), (2.1, 2.90, 'nb')):
        ax.plot([_x0 - .44, _x1 + .44], [_CH[_tt]] * 2, color='0.35', lw=1.0,
                ls=(0, (4, 2)), zorder=4)
    ax.text(3.50, _CH['nb'] + .015, 'chance', fontsize=6.8, color='0.35',
            ha='right', va='bottom')

    ax.set_xlim(-.62, 3.52)
    ax.set_xticks([(xs[0] + xs[1]) / 2, (xs[2] + xs[3]) / 2])
    ax.set_xticklabels(['cued', 'uncued'], fontsize=8.5)
    ax.set_ylabel('Hit rate', fontsize=8.5)
    ax.set_ylim(0, 1.16); ax.set_yticks([0, .25, .5, .75, 1])
    ax.tick_params(labelsize=7.5)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_title(f'behaviour by state\n(n={len(HR)} sessions)', fontsize=9, pad=4)

    # --- row 2 col 5: anchoring dependence index --------------------------------
    ax = fig.add_subplot(g2[7])
    A = HR.dropna(subset=['auc_cued', 'auc_uncued'])
    for _, r in A.iterrows():
        ax.plot([0, 1], [r.auc_cued, r.auc_uncued], color='0.75', lw=.5, zorder=1)
    for x, k, c in ((0, 'auc_cued', CUED_C), (1, 'auc_uncued', UNCUED_C)):
        v = A[k].values
        ax.scatter(np.full(len(v), x) + rng.uniform(-.09, .09, len(v)), v, s=9,
                   color=c, alpha=.7, zorder=3, linewidths=0)
        ax.errorbar(x, v.mean(), yerr=v.std(ddof=1) / np.sqrt(len(v)), color='k',
                    lw=1.3, capsize=6, capthick=1.2, marker='_', ms=16, zorder=4)
    ax.axhline(.5, color='0.5', ls='--', lw=.9, zorder=0)
    ax.text(1.31, .5, 'chance', fontsize=6.5, color='0.45', ha='right', va='bottom')
    p_adi = wilcoxon(A.ADI)[1]
    star = 'n.s.' if p_adi > .05 else ('*' if p_adi > .01 else ('**' if p_adi > .001 else '***'))
    ax.plot([0, 0, 1, 1], [1.02, 1.05, 1.05, 1.02], color='0.3', lw=.9)
    ax.text(.5, 1.07, star, ha='center', fontsize=7.5, color='0.2')
    ax.set_xlim(-.34, 1.34); ax.set_ylim(.2, 1.14)
    ax.set_xticks([0, 1]); ax.set_xticklabels(['cued', 'uncued'], fontsize=8.5)
    ax.set_ylabel('AUC: anchoring predicts success', fontsize=8)
    ax.set_yticks([.25, .5, .75, 1]); ax.tick_params(labelsize=7.5)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_title(f'ADI = {A.ADI.median():+.3f}\n(n={len(A)} sessions)', fontsize=9, pad=4)

    out = (_configured_file("fig1_v2_m_mouse_d_day_pdf", root=FIG, MOUSE=MOUSE, DAY=DAY) if RATE_CMAP == 'viridis'
           else _configured_file("fig1_v2_m_mouse_d_day_rate_cmap_pdf", root=FIG, MOUSE=MOUSE, DAY=DAY, RATE_CMAP=RATE_CMAP))
    plt.savefig(out, dpi=200, bbox_inches='tight')
    print('saved', out)
    plt.show()

    print('\nhit rate by trial type and population state:')
    for k in keys:
        print(f'  {k:10s} {HR[k].mean():.3f} +- {HR[k].std():.3f}')
    for k0, k1, nm in (('cued_A', 'cued_N', 'cued'), ('uncued_A', 'uncued_N', 'uncued')):
        a, b = HR[k0].values, HR[k1].values
        m = np.isfinite(a) & np.isfinite(b)
        print(f'  {nm}: anchored - non-anchored = {np.mean(a[m]-b[m]):+.3f}, '
              f'p={wilcoxon(a[m],b[m])[1]:.3g}, higher in {int((a[m]>b[m]).sum())}/{m.sum()}')
    print(f'\nADI: AUC cued {A.auc_cued.median():.3f}, uncued {A.auc_uncued.median():.3f}, '
          f'ADI {A.ADI.median():+.3f}, p={p_adi:.3g}, >0 in {int((A.ADI>0).sum())}/{len(A)}')


def block_16():
    """Summarise how many cells follow the population anchoring state."""
    global A, ANCH, COLS, DATA, DAY, E, FIG, MOUSE, NONANCH, ORDER, _, _paths, a, ax, axes, d, fig, k, matplotlib, n, np, os, out, pd, per, plt, title, tot, v, vals, w, warnings, wedges
    """Pie charts: what fraction of MEC cells follow the population anchoring state?

    Two pies, stacked: the example session, and every qualifying session pooled.

    Cells are classified against a PER-CELL circular-shift null and compared to a
    LEAVE-ONE-OUT population state -- see percell_pc1.py. Both matter: without the
    null, a cell anchored on most trials trivially "agrees" with a population that is
    also anchored on most trials; without leave-one-out, every cell is correlated
    with a mean it helped build.
    """

    from spatial_manifolds.common import paths as _paths
    import os, warnings, numpy as np, pandas as pd
    warnings.filterwarnings('ignore')
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = 'Arial'

    FIG = str(_paths.WORK_ROOT)
    DATA = str(_paths.DATA_ROOT) + _configured_file('population_state_2')
    ANCH, NONANCH = '#9d5391', '#5f9ea0'
    MOUSE, DAY = 26, 18
    # 'unclassified' is included so the pie accounts for every cell -- cells whose
    # label sequence is constant, or too short after the validity test, cannot be
    # correlated with anything and would otherwise vanish from the denominator.
    ORDER = ['follows', 'independent', 'opposes', 'unclassified']
    COLS = {'follows': ANCH, 'independent': '0.78', 'opposes': NONANCH,
            'unclassified': '0.93'}

    A = pd.read_csv(_configured_file('per_cell_pc1_csv', root=DATA))
    E = A[(A.mouse == MOUSE) & (A.day == DAY)]
    print(f'{len(A)} cells, {A.groupby(["mouse","day"]).ngroups} sessions; '
          f'example {len(E)} cells')

    fig, axes = plt.subplots(2, 1, figsize=(2.9, 5.9))
    for ax, d, title in ((axes[0], E, f'M{MOUSE} D{DAY}\n({len(E)} MEC cells)'),
                         (axes[1], A, f'all sessions\n({len(A)} cells, '
                                      f'{A.groupby(["mouse","day"]).ngroups} sessions)')):
        n = d.cls.value_counts()
        vals = [n.get(k, 0) for k in ORDER]
        tot = sum(vals)
        wedges, _ = ax.pie(vals, colors=[COLS[k] for k in ORDER], startangle=90,
                           counterclock=False,
                           wedgeprops=dict(edgecolor='w', linewidth=1.2))
        for w, k, v in zip(wedges, ORDER, vals):
            if v / tot < .03:
                continue
            a = np.deg2rad((w.theta1 + w.theta2) / 2)
            ax.text(.62 * np.cos(a), .62 * np.sin(a), f'{100*v/tot:.0f}%',
                    ha='center', va='center', fontsize=9,
                    color='w' if k != 'independent' else '0.25', weight='bold')
        ax.set_title(title, fontsize=9, pad=6)
    axes[1].legend([plt.Rectangle((0, 0), 1, 1, color=COLS[k], lw=0) for k in ORDER],
                   ['follows population', 'independent', 'opposes population',
                    'unclassified'],
                   fontsize=7.5, frameon=False, loc='upper center',
                   bbox_to_anchor=(.5, -.04), ncol=1)
    fig.suptitle('Cells following the MEC\npopulation anchoring state', fontsize=10, y=1.0)
    out = _configured_file("population_state_pies_pdf", root=FIG)
    plt.savefig(out, dpi=200, bbox_inches='tight')
    print('saved', out)
    plt.show()

    print('\nexample session:')
    print((100 * E.cls.value_counts(normalize=True)).round(1).to_string())
    print('\nall sessions pooled:')
    print((100 * A.cls.value_counts(normalize=True)).round(1).to_string())
    per = (A.groupby(['mouse', 'day']).cls
            .apply(lambda v: (v == 'follows').mean()))
    print(f'\nper-session fraction following: median {per.median():.3f}, '
          f'range {per.min():.3f}-{per.max():.3f}, '
          f'sessions with >50% following: {int((per > .5).sum())}/{len(per)}')


def main():
    block_2()
    block_4()
    block_6()
    block_18()
    block_16()

if __name__ == "__main__":
    main()
