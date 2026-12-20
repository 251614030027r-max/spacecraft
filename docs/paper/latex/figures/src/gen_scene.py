"""Project the orbital context and capture geometry into vector TikZ artwork."""
import argparse
import json
from pathlib import Path

import numpy as np


def unit(vector):
    return vector / np.linalg.norm(vector)


def xyz(lon, lat):
    lon, lat = np.deg2rad([lon, lat])
    return np.array([np.cos(lon) * np.cos(lat), np.sin(lon) * np.cos(lat), np.sin(lat)])


def coord(point):
    return f"({point[0]:.3f},{point[1]:.3f})"


def path(points):
    return " -- ".join(map(coord, points))


def ring(normal, radius=1.0, samples=120):
    reference = [0, 0, 1] if abs(normal[2]) < .92 else [0, 1, 0]
    u = unit(np.cross(normal, reference))
    v = np.cross(normal, u)
    phase = np.linspace(0, 2*np.pi, samples, endpoint=False)
    return radius * (np.outer(np.cos(phase), u) + np.outer(np.sin(phase), v))


def spacecraft(emit, center, attitude, view, project, half, wing_length, *, detail=True):
    """Draw the same spacecraft bus and solar-wing construction at both scales."""
    hx, hy, hz = half

    def plane(points):
        return path([center + project(attitude @ point) for point in points])

    def poly(points, fill, line="black!68"):
        emit(rf"\filldraw[fill={fill},draw={line},line width=.34pt] " + plane(points) + " -- cycle;")

    def segment(a, b, style):
        emit(rf"\draw[{style}] " + plane([a, b]) + ";")

    def wing(sign):
        root, near, far = sign*hy, sign*(hy+.18), sign*(hy+.18+wing_length)
        segment([0, root, 0], [0, near, 0], "metal!75!black,line width=1pt")
        w = hx*.71
        panel = [(-w, near, 0), (w, near, 0), (w, far, 0), (-w, far, 0)]
        poly(panel, "solar", "solar!65!black")
        cells = np.linspace(near, far, 6)[1:-1] if detail else [(near+far)/2]
        for edge in cells:
            segment([-w, edge, 0], [w, edge, 0], "solargrid,line width=.22pt")
        if detail:
            segment([0, near, 0], [0, far, 0], "solargrid,line width=.21pt")

    side = 1 if view @ attitude[:, 1] >= 0 else -1
    wing(-side)
    for i, shade in enumerate(("metal!91!black", "metal!68!black", "metal!45")):
        j, k = (i+1) % 3, (i+2) % 3
        sign = 1 if view @ attitude[:, i] > 0 else -1
        normal = np.eye(3)[i] * sign * half[i]
        u, v = np.eye(3)[j] * half[j], np.eye(3)[k] * half[k]
        poly([normal-u-v, normal+u-v, normal+u+v, normal-u+v], shade)
        if detail and i == 1:
            poly([normal-.72*u-.70*v, normal+.72*u-.70*v,
                  normal+.72*u+.70*v, normal-.72*u+.70*v], "metal!77!black", "metal!50!black")
            for line in [-.34, 0, .34]:
                segment(normal+line*u-.67*v, normal+line*u+.67*v, "metal!48!black,line width=.24pt")
        if detail and i == 2:
            poly([normal-.73*u-.65*v, normal+.73*u-.65*v,
                  normal+.73*u+.65*v, normal-.73*u+.65*v], "metal!25", "metal!60!black")
    wing(side)


def earth(emit, view, basis, radius):
    emit(rf"\shade[inner color=oceanlight,outer color=oceandark] (0,0) circle ({radius});")
    land = json.loads(Path(__file__).with_name("ne_land.geojson").read_text())
    for feature in land["features"]:
        geom = feature["geometry"]
        polygons = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        for outer, *_ in polygons:
            points = np.array([xyz(*ll) for ll in outer[:-1]])
            depth = points @ view
            if np.max(depth) <= 0 or len(points) < 3:
                continue
            visible = []
            for i, q in enumerate(points):
                p, dp, dq = points[i-1], depth[i-1], depth[i]
                if dp*dq < 0:
                    horizon = unit((dp*q-dq*p)/(dp-dq)) @ basis
                    visible.append(("enter" if dq > 0 else "exit", horizon))
                if dq >= 0:
                    visible.append(("land", q @ basis))
            poly = []
            for i, (key, p) in enumerate(visible):
                previous_key, q = visible[i-1]
                if key == "enter" and previous_key == "exit":
                    a, b = np.arctan2(q[1], q[0]), np.arctan2(p[1], p[0])
                    span = (b-a+np.pi) % (2*np.pi)-np.pi
                    angles = np.linspace(a, a+span, max(3, int(abs(span)*22)))[1:-1]
                    poly.extend(np.transpose([np.cos(angles), np.sin(angles)]))
                poly.append(p)
            if len(poly) >= 3:
                x, y = np.array(poly).T
                if abs(x @ np.roll(y, -1) - y @ np.roll(x, -1))/2 > .002:
                    emit(r"\fill[landmass] " + path(radius*np.array(poly)) + " -- cycle;")
    emit(rf"\draw[geocol!62!black,line width=.52pt] (0,0) circle ({radius});")


def orbital_panel():
    output = []
    emit = output.append
    view = xyz(28, 27)
    east = xyz(118, 0)
    up = np.cross(view, east)
    basis = np.stack([east, up], axis=1)
    a = np.deg2rad(11)
    major = np.cos(a)*east + np.sin(a)*up
    minor = -np.sin(a)*east + np.cos(a)*up
    # The foreshortened ellipse is an orthographic projection of a circular orbit.
    minor = .32*minor - np.sqrt(1-.32**2)*view

    def orbit(angle):
        return 2.36*(np.outer(np.cos(angle), major)+np.outer(np.sin(angle), minor)) @ basis

    front = np.linspace(np.pi, 2*np.pi, 142)
    back = np.linspace(0, np.pi, 142)
    emit(r"\draw[orbitback] " + path(orbit(back)) + ";")
    earth(emit, view, basis, .73)
    emit(r"\draw[orbitfront] " + path(orbit(front)) + ";")
    motion = orbit(np.deg2rad(np.linspace(302,313,20)))
    emit(r"\draw[orbitfront,-{Stealth[length=3.5pt]}] " + path(motion) + ";")

    axes = [([1.09, 0, 0], "X", "below left"), ([0, .99, 0], "Y", "below"), ([0, 0, .91], "Z", "above")]
    for direction, letter, anchor in axes:
        emit(r"\draw[eci] (0,0) -- " + coord(direction @ basis)
             + rf" node[{anchor},tag] {{${letter}_{{\mathrm{{I}}}}$}};")
    emit(r"\fill[black!78] (0,0) circle (.76pt);")
    emit(r"\node[tag,anchor=south east] at (-.11,.06) {$\FI$};")
    mark = orbit([np.deg2rad(127)])[0]
    emit(r"\draw[orbitlabel] " + coord(mark) + " -- (-1.92,.70);")
    emit(r"\node[tag,anchor=south west,geocol!75!black] at (-2.36,.70) {Reference orbit};")

    target, chaser = orbit(np.deg2rad([23, 310]))
    for kind, center, angle, wings, h in (
        ("T", target, 57, .86, (.63,.45,.46)),
        ("C", chaser, 20, 1.04, (.55,.42,.40)),
    ):
        yaw = np.deg2rad(angle)
        attitude = np.array([[np.cos(yaw),-np.sin(yaw),0],[np.sin(yaw),np.cos(yaw),0],[0,0,1]])
        if kind == "C":
            pitch,roll=np.deg2rad([20,10])
            Ry=np.array([[np.cos(pitch),0,np.sin(pitch)],[0,1,0],[-np.sin(pitch),0,np.cos(pitch)]])
            Rx=np.array([[1,0,0],[0,np.cos(roll),-np.sin(roll)],[0,np.sin(roll),np.cos(roll)]])
            attitude=attitude@Ry@Rx
        spacecraft(emit, center, attitude, view, lambda p: .245*(p @ basis), h, wings, detail=False)
        # Body frames at the two bus centers, drawn with the actual schematic attitudes.
        for index,letter in enumerate("xyz"):
            direction=attitude[:,index] @ basis
            end=center+.77*direction
            emit(r"\draw[black!80,line width=.47pt,-{Stealth[length=2.7pt]}] " + path([center,end]) + ";")
            labelpos=end+.13*unit(direction)
            emit(rf"\node[tag,font=\scriptsize,inner sep=.5pt] at {coord(labelpos)} {{${letter}_{{\mathrm{{{kind}}}}}$}};")
        name="Target" if kind=="T" else "Chaser"
        offset=np.array([.76,.61 if kind=="T" else -.72])
        emit(rf"\node[tag,anchor=west] at {coord(center+offset)} {{{name} $\mathcal{{F}}_{{\mathrm{{{kind}}}}}$}};")
    emit(r"\coordinate (zoom) at (3.65,-.30);")
    return output


def local_panel():
    output = []
    emit = output.append
    scale = .323
    view = unit(np.array([-.40, -.84, .38]))
    right = unit(np.cross([0, 0, 1], view))
    up = np.cross(view, right)
    basis = scale*np.stack([right, up], axis=1)

    def project(points):
        return np.asarray(points) @ basis

    def stroke(points, style, closed=False):
        tail = " -- cycle;" if closed else ";"
        emit(rf"\draw[{style}] " + path(project(points)) + tail)

    def fill(points, color, opacity=1):
        emit(rf"\fill[{color},opacity={opacity}] " + path(project(points)) + " -- cycle;")

    def label(text, point, anchor="west", style=""):
        emit(rf"\node[tag,anchor={anchor},{style}] at {coord(point)} {{{text}}};")

    def callout(text, point, position, anchor="west", color="black!71"):
        emit(rf"\draw[{color},line width=.39pt] " + path([point, position]) + ";")
        label(text, position, anchor, color)

    center = np.zeros(3)
    port = np.array([-1.5,0,0])
    capture = np.array([-3.,0,0])
    mouth = np.array([-6.3,0,0])
    axis = np.array([-1.,0,0])
    chaser = np.array([3.6,-9.0,-1.35])
    sphere_radius = 6.
    half_angle = np.deg2rad(35)
    circular = ring(axis)
    rays = np.cos(half_angle)*axis + np.sin(half_angle)*circular

    def boundary(radius):
        b = rays @ port
        return port + (-b + np.sqrt(b*b-port@port+radius**2))[:,None]*rays

    def silhouette(points):
        d = project(points-port)
        slopes = d[:,1]/d[:,0]
        return [int(np.argmin(slopes)),int(np.argmax(slopes))]

    def skin(near, far):
        a, b = silhouette(far)
        return np.array([near[a],far[a],far[b],near[b]])

    # Back surfaces sit under the constraint geometry and hardware.
    emit(rf"\fill[geocol!1.8] (0,0) circle ({sphere_radius*scale:.3f});")
    emit(rf"\draw[sphere] (0,0) circle ({sphere_radius*scale:.3f});")
    equator = ring(np.array([0.,0.,1.]), sphere_radius)
    stroke(equator, "black!27,line width=.34pt,densely dotted", True)

    first = port + rays/np.cos(half_angle)
    inner = boundary(sphere_radius)
    outer = boundary(sphere_radius+.5)
    last = port + 5.75*rays/np.cos(half_angle)
    fill(skin(first,last), "conecol!9")
    fill(last, "conecol!9", .82)
    fill(skin(first,outer), "conecol!20", .77)
    fill(outer, "conecol!26", .58)
    for rim, style in [(first,"conecol!75!black,line width=.46pt"),
                       (last,"conecol!66,line width=.50pt"),
                       (inner,"conecol!75!black,line width=.42pt,densely dashed"),
                       (outer,"conecol!81,line width=.57pt")]:
        stroke(rim, style, True)
    for tangent in silhouette(last):
        stroke([first[tangent],last[tangent]], "conecol!76,line width=.52pt")
        stroke([port,first[tangent]], "conecol!66,line width=.39pt,densely dotted")

    top_generator = circular[silhouette(last)[0]]
    angle = np.linspace(0,half_angle,28)
    arc = port + 3.02*(np.outer(np.cos(angle),axis) + np.outer(np.sin(angle),top_generator))
    stroke(arc, "conecol!85!black,line width=.42pt")
    label(r"$\vartheta_{\mathrm{c}}$", project(arc[len(arc)//2])+[-.06,.02],
          "east", "conecol!85!black")

    # Camera cone and boresight: use the same orientation for the bus and optics.
    camera = unit(port-chaser + 2.12*up)
    wing = unit(np.cross([0,0,1],camera))
    attitude = np.stack([camera,wing,np.cross(camera,wing)], axis=1)
    aperture = chaser + .67*camera
    fov_rim = aperture + 2.73*camera + 1.63*ring(camera)
    v = project(fov_rim-aperture)
    axis2 = unit(project(camera))
    cross2 = np.array([-axis2[1],axis2[0]])
    sides = (v @ cross2)/(v @ axis2)
    i,j = np.argmin(sides),np.argmax(sides)
    fill([aperture,fov_rim[i],fov_rim[j]], "geocol!10", .92)
    fill(fov_rim, "geocol!8", .84)
    stroke(fov_rim, "geocol!61,line width=.40pt", True)
    for index in [i,j]:
        stroke([aperture,fov_rim[index]], "geocol!57,line width=.42pt")
    stroke([aperture,aperture+2.18*camera],
           "geocol!85!black,line width=.58pt,-{Stealth[length=3pt]}")
    label(r"$\vect{e}_{\mathrm{C}}$", project(aperture+2.34*camera)+[-.02,.12],
          "south east", "geocol!85!black")
    # Keep the center-to-center position line legible across the FOV.
    stroke([center,chaser],
           "black!80,line width=.62pt,-{Stealth[length=3.25pt]},shorten >=11pt")
    label(r"$\brho$", project(.42*chaser)+[-.04,-.09], "north")

    spacecraft(emit, project(center), np.eye(3), view, project, (.95,.75,.57), 1.22)
    stroke([[-.95,0,0],port], "black!76,line width=1.05pt")
    rim = port + ring(axis,.20,56)
    fill(rim,"metal!55")
    stroke(rim,"black!70,line width=.43pt", True)
    stroke([port,[-7.7,0,0]], "geocol!85!black,line width=.55pt,densely dashed,-{Stealth[length=3pt]}")
    spacecraft(emit, project(chaser), attitude, view, project, (.67,.50,.45), 1.16)
    emit(rf"\filldraw[fill=solar!50,draw=black!70,line width=.39pt] {coord(project(aperture))} circle (1.6pt);")

    spin = unit(np.array([.33,.19,1.]))
    stroke([.66*spin,3.43*spin], "spincol!82!black,line width=.70pt,-{Stealth[length=3.2pt]}")
    spin_loop = 2.57*spin + ring(spin,.53,80)[6:73]
    stroke(spin_loop, "spincol!86!black,line width=.53pt,-{Stealth[length=2.6pt]}")
    label(r"$\bs$", project(3.43*spin)+[.07,.01], "south west", "spincol!80!black")

    sphere_mark = sphere_radius*scale*np.array([np.cos(.64),np.sin(.64)])
    callout(r"Operation sphere $\rhos$", sphere_mark, [1.55,1.58])
    cone_mark = project(.69*last[silhouette(last)[0]] + .31*first[silhouette(last)[0]])
    callout(r"Approach cone $\Kset$", cone_mark, [-2.15,1.47], "east", "conecol!77!black")
    label(r"Target", [.46,.70])
    label(r"Chaser", project(chaser)+[.25,-.46], "north")
    fov_edge = project(fov_rim)
    mark = fov_edge[np.argmax(fov_edge[:,0] + .8*fov_edge[:,1])]
    callout("FOV", mark, [1.70,.57], "west", "geocol!70!black")
    label(r"$\bnp$", project([-7.75,0,0])+[-.16,.04], "east", "geocol!86!black")

    for point, color, pos, anchor, text in [
        (port, "black!83", [-.11,-.63], "north west", r"$\bpport$"),
        (capture, "red!64!black", [-.86,-1.00], "north", r"$\bpcap$"),
        (mouth, "conecol!75!black", [-2.47,-.62], "east", r"$\brhom$"),
    ]:
        emit(rf"\fill[{color}] {coord(project(point))} circle (1.35pt);")
        callout(text, project(point), pos, anchor, color)
    patch = project(outer)
    point = patch[np.argmin(patch[:,1] + .62*patch[:,0])]
    callout(r"Mouth region $\Km$", point, [-2.24,-1.66], "east", "conecol!77!black")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orbit_file", type=Path)
    parser.add_argument("local_file", type=Path)
    args = parser.parse_args()
    args.orbit_file.write_text("\n".join(orbital_panel())+"\n")
    args.local_file.write_text("\n".join(local_panel())+"\n")
