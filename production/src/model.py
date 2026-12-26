"""HAL commercial geometry. Evaluate the project dimensions and assembly
recipes from analytic surfaces. Nothing here reads a mesh, drawing or raster.
The physical axes are X across the chassis, Y up and Z forward, in metres.
"""
from design import *
from codec import save,decoded
from collections import defaultdict
from math import pi,cos,sin,sqrt,acos
import numpy as np
A=np.asarray
def norm(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-16)

def grid(tex,us,vs,point,normal,uv=None,smooth=True):
    # Pick the short diagonal on curved panels, with alternating ties.
    us,vs=tuple(us),tuple(vs)
    samples=[(u,v) for v in vs for u in us]
    xyz=np.array([point(*q) for q in samples],float)
    x,y,w,h=AT[tex]
    charts=np.array([uv(*q) if uv else q for q in samples],float)
    coords=(charts*(w,h)+(x,y))/1024
    idx=np.arange(len(samples)).reshape(len(vs),len(us))
    a,b,c,d=[z.ravel() for z in (idx[:-1,:-1],idx[:-1,1:],idx[1:,1:],idx[1:,:-1])]
    ac=np.sum((xyz[a]-xyz[c])**2,axis=1)
    bd=np.sum((xyz[b]-xyz[d])**2,axis=1)
    invert=np.where(abs(ac-bd)<1e-12,(a+a//len(us))%2,bd<ac)
    quad=np.where(invert[:,None],np.column_stack((b,c,d,a)),np.column_stack((a,b,c,d)))
    faces=quad[:,[0,1,2,2,3,0]].reshape(-1,3)
    verts=xyz[faces]
    cross=np.cross(verts[:,1]-verts[:,0],verts[:,2]-verts[:,0])
    use=np.linalg.norm(cross,axis=1)>1.e-10
    faces=faces[use]
    if not len(faces):return
    unit=norm(cross[use])
    outward=normal(verts[use].mean(1)) if callable(normal) else normal
    rev=np.einsum('ij,ij->i',unit,np.broadcast_to(outward,unit.shape))<0
    faces[rev]=faces[rev,::-1]
    unit[rev]*=-1
    if smooth and len(faces)>2:
        # Angle weighting keeps the highlights stable on long thin coachwork.
        acc=np.zeros_like(xyz)
        for j in range(3):
            origin=xyz[faces[:,j]]
            s=norm(xyz[faces[:,(j+1)%3]]-origin)
            t=norm(xyz[faces[:,(j+2)%3]]-origin)
            scale=np.array([acos(v) for v in np.clip(np.sum(s*t,axis=1),-1,1)])
            np.add.at(acc,faces[:,j],unit*scale[:,None])
        for left,right in [(idx[:,0],idx[:,-1]),(idx[0],idx[-1])]:
            if np.max(abs(xyz[left]-xyz[right]))<1e-8:
                acc[left]=acc[right]=acc[left]+acc[right]
        normals=norm(acc)[faces]
        bad=np.sum(normals*unit[:,None],axis=2)<.55
        normals=np.where(bad[:,:,None],unit[:,None],normals)
    else:normals=np.broadcast_to(unit[:,None],(len(faces),3,3))
    # Discard sub-nanounit numerical noise and negative zero before export.
    normals=np.round(normals,10)+0.0
    groups[group].append((xyz[faces],coords[faces],normals))

S=(0.,1.)
def steps(k,l):return np.linspace(0,1,1+(l if far else k))
def box(p,size,tex,decals=None):
    # Inset six planar faces and close the twelve bevels and eight corners.
    # Mounting faces remain on the specified planes. Keep trim and switchgear sharp.
    p=A(p,float);h=A(size,float)*.5
    chamfer=0.
    if not far and min(h)>.032 and (max(h)>.46 or decals or tex in ('amber','rubber','red','chrome')):
        used=sum(sum(len(t[0]) for t in sub) for sub in groups.values())
        if used<3600:chamfer=min(.023,min(h)*.18)
    span=h-chamfer
    for i in range(3):
        for sign in (-1,1):
            outward=np.eye(3)[i]*sign
            u=np.eye(3)[2 if i!=2 else 0]*(-sign if i==0 else sign if i==2 else 1)
            v=np.eye(3)[0 if i==1 else 1]
            centre=p+outward*h[i]
            grid((decals or {}).get((i,sign),tex),S,S,lambda a,b:centre+span*((2*a-1)*u+(1-2*b)*v),outward,smooth=False)
    if not chamfer:return
    for i in range(3):
        for s in (-1,1):
            for t in (-1,1):
                u=np.eye(3)[(i+1)%3]*s
                v=np.eye(3)[(i+2)%3]*t
                def edge(a,b):
                    return p+(u+v+np.eye(3)[i]*(2*a-1))*span+chamfer*((1-b)*u+b*v)
                grid(tex,S,S,edge,u+v,smooth=False)
    for i in range(8):
        signs=np.array([1 if i&(1<<j) else -1 for j in range(3)])
        pts=p+span*signs+np.diag(signs*chamfer)
        grid(tex,S,S,lambda a,b:pts[2 if b else int(a)],signs,smooth=False)
def rod(a,b,r,tex='rubber',k=6,ends=False):
    a=A(a,float);b=A(b,float)
    axis=norm(b-a)
    u=norm(np.cross(axis,np.eye(3)[abs(axis).argmin()]))
    v=np.cross(axis,u)
    samples=np.linspace(0.,1.,k+1)
    def ray(t):return r*(u*cos(2*pi*t)+v*sin(2*pi*t))
    def normal(pts):
        d=pts-a
        return d-(d@axis)[:,None]*axis
    grid(tex,samples,S,lambda t,z:a+(b-a)*z+ray(t),normal)
    if ends:
        for centre,d in [(a,-axis),(b,axis)]:
            grid(tex,samples,S,lambda t,s:centre+s*ray(t),d,lambda t,s:(.5+.49*s*cos(t*2*pi),.5-.49*s*sin(t*2*pi)),False)

def count():return sum(len(t[0]) for sub in groups.values() for t in sub)

def slab(a,b,h,H,w,tex,sides=None,x=0):
    assert b>a and H>h and w>0
    box((x,(H+h)/2,(a+b)/2),(2*w,H-h,b-a),tex,sides)

def sides(tex):return {(0,d):tex for d in (-1,1)}

def eaves(a,b,y,h,w,tex):
    # Rolled roof edge following an elliptical quadrant at both gutters
    r=min(.17,w*.15);n=2 if far else 7
    slab(a,b,y,y+h,w-r,tex)
    for d in [-1,1]:
        def point(u,v):return (d*(w-r+r*cos(u)),y+h*sin(u),a+v*(b-a))
        angles=np.linspace(0,pi/2,n+1)
        grid(tex,angles,S,point,lambda p:(p-[d*(w-r),y,0])*[1,1,0],lambda u,v:(u*2/pi,v))
        for v in S:
            c=A([d*(w-r),y,a+v*(b-a)])
            grid(tex,angles,S,lambda u,t:c+t*(A(point(u,v))-c),(0,0,2*v-1),lambda u,t:(.5+.47*t*cos(u),.5+.47*t*sin(u)))

def dims(k):
    people='omnibus' in k or 'break' in k
    covered=people or 'delivery' in k or 'combo' in k or 'business' in k
    length={'benz_break12':4.478,'benz_break8':3.918,'benz_omnibus':3.475,'benz_delivery':3.07,
      'benz_delivery_1898':3.279,'daimler_business':3.489,'benz_combo':2.975,'benz_combo_1900':3.195,
      'benz_truck_1900':4.135,'benz_truck_250':4.671,'benz_truck_500':5.425,'daimler_truck_1896':4.39,
      'daimler_truck_1898':4.13,'daimler_heavy_1898':5.32,'daimler_cardan':5.704,
      'daimler_cardan_155':4.316,'daimler_cardan_250':4.678,'daimler_cardan_375':5.115}[k]
    r=.282+length*.063;w=.526+length*.081
    b=length*.5;a=-b;ax=[b-.244-r,a+.159+r*1.248]
    return a,b,ax,r,w,people,covered

def spoked(ax,r,w):
    global group
    # The smaller front wheel steers under the platform. A metal tyre
    # shrinks around the felloe, and each spoke tapers toward its tenon.
    spokes=6 if far else 12
    section=[(-.05,.85),(-.056,1),(.056,1),(.05,.85),(-.05,.85)] if far else [
        (-.039,.844),(-.051,.88),(-.054,.965),(-.062,.966),(-.062,.992),
        (-.052,1),(.052,1),(.062,.992),(.062,.966),(.054,.965),(.051,.88),(.039,.844),(-.039,.844)]
    target=1540 if far else 8550
    per=48 if far else 128
    n=max(8 if far else 12,4*round((target-count()-4*spokes*(6 if far else 12))/(4*per)))
    for i,z in enumerate(ax):
        group=f'tire{i+1}Shape'
        R=r if i else r*.784
        angles=np.linspace(0,2*pi,n+1)
        for side in (-1,1):
            x=side*w
            for a,b in zip(section,section[1:]):
                def lathe(t,v):
                    radius=R*(a[1]+v*(b[1]-a[1]))
                    return x+a[0]+v*(b[0]-a[0]),R+radius*cos(t),z+radius*sin(t)
                def outward(q):
                    radial=norm((q-[x,R,z])*[0,1,1])
                    return radial*(b[0]-a[0])+[(a[1]-b[1])*R,0,0]
                grid('iron' if min(a[1],b[1])>=.966 else 'planks',angles,S,lathe,outward,lambda t,v:(t/(2*pi),v))
            for phi in np.arange(spokes)*2*pi/spokes:
                def spoke(t,v):
                    radius=R*(.13+.746*v)
                    half=(.026 if i else .024)*(1.24-.51*v)
                    off=half*cos(t)
                    return x+half*sin(t),R+radius*cos(phi)-off*sin(phi),z+radius*sin(phi)+off*cos(phi)
                axis=np.array([0.,cos(phi),sin(phi)])
                def radial(q):
                    offset=q-[x,R,z]
                    return offset-(offset@axis)[:,None]*axis
                grid('planks',np.linspace(0,2*pi,4 if far else 7),S,spoke,radial,lambda t,v:(t/(2*pi),v))
            rod((x-.111,R,z),(x+.111,R,z),.18*R,'ruby',n,True)
            if not far:rod((x+side*.103,R,z),(x+side*.145,R,z),.068,'steel',n,True)
    group='body'


def bench(z,t,w):
    slab(z-.226,z+.214,t,t+.119,w,'iron')
    slab(z-.242,z-.171,t+.105,t+.472,w,'planks')
    if far:return
    for y in [t+.187,t+.342]:box((0,y,z-.163),(w*1.99,.127,.087),'iron')
    for x in [-w+.042,w-.042]:
        rod((x,t+.028,z+.19),(x,t+.316,z+.19),.024,'steel')
        rod((x,t+.304,z+.209),(x,t+.304,z-.204),.023,'steel')

def carriage(k):
    a,b,ax,r,w,people,covered=dims(k)
    deck=w-.182;t=r*1.59
    motor='cardan' in k or '1900' in k or 'heavy' in k
    for x in [-.41,.41]:
        slab(a,b,t-.183,t-.046,.057,'planks',x=x)
    for i,z in enumerate(ax):
        y=r*(1 if i else .784)
        rod((-w,y,z),(w,y,z),.055,'iron',6 if far else 14)
        for x in [-.407,.407]:
            if far:
                box((x,(t+y)*.5,z),(.088,t-y,.168),'iron')
                continue
            for j in range(3):
                p=[(x,y+.047+.12*u*u+.029*j,z+(.517-.061*j)*u) for u in np.linspace(-1,1,5)]
                for u,v in zip(p,p[1:]):rod(u,v,.016,'iron',4)
            for d in [-1,1]:rod((x,y+.167,z+.498*d),(x,t-.062,z+.498*d),.027,'iron')
    slab(a,b,t-.077,t,deck,'planks')
    z=b-(1.046 if motor else .559);y=t+.361
    slab(z-.279,z+.209,t,y,deck-.082,'ruby',sides('timber'))
    bench(z,y,deck-.061)
    if motor:slab(b-.734,b,t,t+.681,deck*.697,'ruby',sides('vents')|{(2,1):'grille'})
    else:slab(a+.12,a+.81,t-.391,t+.037,.347,'iron',sides('vents'))
    rod((.239,t,z+.216),(.239,y+.498,z+.306),.026,'iron')
    rod((-.086,y+.498,z+.306),(.426,y+.498,z+.306),.024,'planks')
    if not far:
        for d in [-1,1]:
            rod((d*.362,r,ax[1]),(d*.426,r,ax[1]),.203,'iron',18,True)
            rod((d*.411,r,ax[1]),(d*.444,r,ax[1]),.134,'steel',16,True)
            box((d*deck,t-.152,z),(.321,.056,.571),'iron')
            rod((d*deck,t-.152,z-.172),(d*deck*.84,t-.051,z-.172),.029,'iron')
            rod((d*deck,t-.152,z+.172),(d*deck*.84,t-.051,z+.172),.029,'iron')
        rod((0,r,ax[1]),(0,t-.129,b-.418),.052,'iron',12)
    last=z-.339
    cover=t+1.795
    if people:
        if 'break' in k:
            for zz in np.linspace(a+.429,last-.331,3 if '12' in k else 2):
                slab(zz-.157,zz+.161,t,t+.338,deck-.109,'planks')
                bench(zz,t+.338,deck-.061)
        else:
            slab(a,last,t,t+.868,deck,'ruby',sides('door'))
            slab(a,last,t+.868,cover,deck,'ivory',sides('bay')|{(2,d):'bay' for d in [-1,1]})
    elif covered:
        slab(a,last,t,t+1.456,deck-.039,'ruby',sides('panel')|{(2,-1):'timber'})
        cover=t+1.457
        if not far:
            for d in [-1,1]:
                box((d*(deck-.04),t+.701,(a+last)*.5),(.032,.134,last-a),'ivory')
    else:
        for d in [-1,1]:
            x=d*(deck-.034)
            slab(a,last,t,t+.471,.041,'planks',sides('timber'),x)
            for zz in np.linspace(a+.055,last-.055,3 if far else 6):box((x,t+.221,zz),(.108,.597,.077),'iron')
        for zz in [a+.039,last-.039]:box((0,t+.24,zz),(deck*1.93,.481,.077),'ruby',{(2,1):'timber',(2,-1):'timber'})
    if covered:
        roof=last+.051 if not people else z+.448
        eaves(a-.06,roof,cover,.115,deck+.077,'iron')
        for d in [-1,1]:
            for zz in [a+.029,roof-.071]:rod((d*deck,t,zz),(d*deck,cover+.018,zz),.029,'planks')
            if not far:rod((d*deck,cover-.077,a),(d*deck,cover-.077,roof),.023,'planks')
    for d in [-1,1]:
        x=d*deck
        box((x,t+.319,b),(.135,.185,.14),'steel',{(2,1):'head'})
        rod((x,t-.063,b-.032),(x,t+.473,b-.032),.029,'iron')
        box((x,t+.038,a),(.123,.112,.119),'iron',{(2,-1):'red'})
        if not far:box((x,t+.439,b),(.154,.047,.141),'iron')
    spoked(ax,r,w)

def base_shape(k,v,level):
    global group,far,groups,tiny,key
    group='body';groups=defaultdict(list);key=k
    far=level.startswith('lod');tiny=False
    carriage(k)
    return groups

def fittings_ini(k,v):
    a,b,ax,r,w,people,covered=dims(k);t=r*1.59
    return [f'$LIGHT_FORWARD {d*(w-.182):.4f} {t+.319:.4f} {b+.07:.4f}' for d in [-1,1]]+[f'$LIGHT_BACKWARD {d*(w-.182):.4f} {t+.038:.4f} {a-.06:.4f}' for d in [-1,1]]+[f'$PARTICLE_MOVEMENT vehicle_medium 0.21 {t-.138:.4f} {a+.12:.4f}']

def construct(k, v, level):
    from refit import refit
    return refit(k, level, base_shape(k, v, level))
