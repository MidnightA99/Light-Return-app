import streamlit as st
import plotly.graph_objects as go
import numpy as np

# ============================================================
# PHYSICALLY ACCURATE RAY TRACER WITH HOTSPOT TRACKING
# ============================================================
class PhysicallyAccurateRayTracer:
    """
    Physically accurate Monte Carlo path tracer with per-surface tracking
    and spatial hotspot mapping.
    """
    
    def __init__(self, room_dims, screen_size, reflectances, viewer_pos, 
                 num_rays=50000, max_depth=10):
        self.L, self.W, self.H = room_dims
        self.W_s, self.H_s = screen_size
        self.viewer_pos = np.array(viewer_pos)
        self.num_rays = num_rays
        self.max_depth = max_depth
        
        self.rho = {
            'screen': reflectances['screen'],
            'left': reflectances['left'],
            'right': reflectances['right'],
            'ceiling': reflectances['ceiling'],
            'floor': reflectances.get('floor', 0.0),
            'front': reflectances.get('front', 0.0),
            'back': reflectances.get('back', 0.0)
        }
        
        self.screen_center = np.array([0, self.W/2, self.H/2])
        self.screen_normal = np.array([1, 0, 0])
        
        # Hotspot tracking
        self.res = 15
        self.heatmaps = {
            'back': np.zeros((self.res, self.res)),
            'left': np.zeros((self.res, self.res)),
            'right': np.zeros((self.res, self.res)),
            'floor': np.zeros((self.res, self.res)),
            'ceiling': np.zeros((self.res, self.res)),
            'front': np.zeros((self.res, self.res))
        }
    
    def generate_screen_samples(self, n_samples):
        y = np.random.uniform(self.W/2 - self.W_s/2, self.W/2 + self.W_s/2, n_samples)
        z = np.random.uniform(self.H/2 - self.H_s/2, self.H/2 + self.H_s/2, n_samples)
        x = np.zeros(n_samples)
        return np.column_stack([x, y, z])
    
    def cosine_weighted_hemisphere(self, normal, n_samples):
        phi = np.random.uniform(0, 2*np.pi, n_samples)
        u = np.random.uniform(0, 1, n_samples)
        
        cos_theta = np.sqrt(u)
        sin_theta = np.sqrt(1 - u)
        
        if abs(normal[0]) > 0.99:
            tangent = np.array([0, 1, 0])
        else:
            tangent = np.cross(normal, [1, 0, 0])
        tangent = tangent / np.linalg.norm(tangent)
        bitangent = np.cross(normal, tangent)
        
        directions = (
            cos_theta[:, np.newaxis] * normal[np.newaxis, :] +
            sin_theta[:, np.newaxis] * np.cos(phi)[:, np.newaxis] * tangent[np.newaxis, :] +
            sin_theta[:, np.newaxis] * np.sin(phi)[:, np.newaxis] * bitangent[np.newaxis, :]
        )
        
        return directions / np.linalg.norm(directions, axis=1, keepdims=True)
    
    def intersect_room(self, origins, directions):
        n_rays = len(origins)
        t_min = np.full(n_rays, np.inf)
        hit_normal = np.zeros((n_rays, 3))
        surface_name = np.full(n_rays, '', dtype=object)
        
        # Front wall (x=0)
        valid = np.abs(directions[:, 0]) > 1e-10
        t = np.where(valid, -origins[:, 0] / np.where(valid, directions[:, 0], 1), np.inf)
        mask = valid & (t > 1e-6) & (t < t_min) & (directions[:, 0] < 0)
        if np.any(mask):
            hit_pts = origins[mask] + t[mask, np.newaxis] * directions[mask]
            in_bounds = (
                (hit_pts[:, 1] >= 0) & (hit_pts[:, 1] <= self.W) &
                (hit_pts[:, 2] >= 0) & (hit_pts[:, 2] <= self.H)
            )
            valid_idx = np.where(mask)[0][in_bounds]
            t_min[valid_idx] = t[mask][in_bounds]
            hit_normal[valid_idx] = [1, 0, 0]
            surface_name[valid_idx] = 'front'
        
        # Back wall (x=L)
        valid = np.abs(directions[:, 0]) > 1e-10
        t = np.where(valid, (self.L - origins[:, 0]) / np.where(valid, directions[:, 0], 1), np.inf)
        mask = valid & (t > 1e-6) & (t < t_min) & (directions[:, 0] > 0)
        if np.any(mask):
            hit_pts = origins[mask] + t[mask, np.newaxis] * directions[mask]
            in_bounds = (
                (hit_pts[:, 1] >= 0) & (hit_pts[:, 1] <= self.W) &
                (hit_pts[:, 2] >= 0) & (hit_pts[:, 2] <= self.H)
            )
            valid_idx = np.where(mask)[0][in_bounds]
            t_min[valid_idx] = t[mask][in_bounds]
            hit_normal[valid_idx] = [-1, 0, 0]
            surface_name[valid_idx] = 'back'
        
        # Left wall (y=0)
        valid = np.abs(directions[:, 1]) > 1e-10
        t = np.where(valid, -origins[:, 1] / np.where(valid, directions[:, 1], 1), np.inf)
        mask = valid & (t > 1e-6) & (t < t_min) & (directions[:, 1] < 0)
        if np.any(mask):
            hit_pts = origins[mask] + t[mask, np.newaxis] * directions[mask]
            in_bounds = (
                (hit_pts[:, 0] >= 0) & (hit_pts[:, 0] <= self.L) &
                (hit_pts[:, 2] >= 0) & (hit_pts[:, 2] <= self.H)
            )
            valid_idx = np.where(mask)[0][in_bounds]
            t_min[valid_idx] = t[mask][in_bounds]
            hit_normal[valid_idx] = [0, 1, 0]
            surface_name[valid_idx] = 'left'
        
        # Right wall (y=W)
        valid = np.abs(directions[:, 1]) > 1e-10
        t = np.where(valid, (self.W - origins[:, 1]) / np.where(valid, directions[:, 1], 1), np.inf)
        mask = valid & (t > 1e-6) & (t < t_min) & (directions[:, 1] > 0)
        if np.any(mask):
            hit_pts = origins[mask] + t[mask, np.newaxis] * directions[mask]
            in_bounds = (
                (hit_pts[:, 0] >= 0) & (hit_pts[:, 0] <= self.L) &
                (hit_pts[:, 2] >= 0) & (hit_pts[:, 2] <= self.H)
            )
            valid_idx = np.where(mask)[0][in_bounds]
            t_min[valid_idx] = t[mask][in_bounds]
            hit_normal[valid_idx] = [0, -1, 0]
            surface_name[valid_idx] = 'right'
        
        # Floor (z=0)
        valid = np.abs(directions[:, 2]) > 1e-10
        t = np.where(valid, -origins[:, 2] / np.where(valid, directions[:, 2], 1), np.inf)
        mask = valid & (t > 1e-6) & (t < t_min) & (directions[:, 2] < 0)
        if np.any(mask):
            hit_pts = origins[mask] + t[mask, np.newaxis] * directions[mask]
            in_bounds = (
                (hit_pts[:, 0] >= 0) & (hit_pts[:, 0] <= self.L) &
                (hit_pts[:, 1] >= 0) & (hit_pts[:, 1] <= self.W)
            )
            valid_idx = np.where(mask)[0][in_bounds]
            t_min[valid_idx] = t[mask][in_bounds]
            hit_normal[valid_idx] = [0, 0, 1]
            surface_name[valid_idx] = 'floor'
        
        # Ceiling (z=H)
        valid = np.abs(directions[:, 2]) > 1e-10
        t = np.where(valid, (self.H - origins[:, 2]) / np.where(valid, directions[:, 2], 1), np.inf)
        mask = valid & (t > 1e-6) & (t < t_min) & (directions[:, 2] > 0)
        if np.any(mask):
            hit_pts = origins[mask] + t[mask, np.newaxis] * directions[mask]
            in_bounds = (
                (hit_pts[:, 0] >= 0) & (hit_pts[:, 0] <= self.L) &
                (hit_pts[:, 1] >= 0) & (hit_pts[:, 1] <= self.W)
            )
            valid_idx = np.where(mask)[0][in_bounds]
            t_min[valid_idx] = t[mask][in_bounds]
            hit_normal[valid_idx] = [0, 0, -1]
            surface_name[valid_idx] = 'ceiling'
        
        # Check for screen hits
        front_mask = surface_name == 'front'
        if np.any(front_mask):
            front_pts = origins[front_mask] + t_min[front_mask, np.newaxis] * directions[front_mask]
            on_screen = (
                (front_pts[:, 1] >= self.W/2 - self.W_s/2) & 
                (front_pts[:, 1] <= self.W/2 + self.W_s/2) &
                (front_pts[:, 2] >= self.H/2 - self.H_s/2) & 
                (front_pts[:, 2] <= self.H/2 + self.H_s/2)
            )
            screen_indices = np.where(front_mask)[0][on_screen]
            surface_name[screen_indices] = 'screen'
        
        hit_points = origins + t_min[:, np.newaxis] * directions
        return hit_points, hit_normal, surface_name, t_min
    
    def check_viewer_intersection(self, origins, hit_points):
        eye_radius = 0.15
        V = self.viewer_pos
        
        ray_vec = hit_points - origins
        ray_len_sq = np.sum(ray_vec**2, axis=1)
        to_viewer = V - origins
        
        safe_mask = ray_len_sq > 1e-10
        t = np.zeros(len(origins))
        t[safe_mask] = np.sum(to_viewer[safe_mask] * ray_vec[safe_mask], axis=1) / ray_len_sq[safe_mask]
        t = np.clip(t, 0, 1)
        
        closest = origins + t[:, np.newaxis] * ray_vec
        dist_sq = np.sum((V - closest)**2, axis=1)
        
        return dist_sq < (eye_radius**2)
    
    def trace(self, emitter_pos=None, emitter_power=1.0):
        screen_irradiance = {s: 0.0 for s in self.rho.keys() if s != 'screen'}
        viewer_radiance = {s: 0.0 for s in self.rho.keys() if s != 'screen'}
        
        origins = self.generate_screen_samples(self.num_rays)
        directions = self.cosine_weighted_hemisphere(self.screen_normal, self.num_rays)
        
        throughput = np.full(self.num_rays, self.rho['screen'])
        last_surface = np.full(self.num_rays, 'screen', dtype=object)
        last_hit_point = np.zeros((self.num_rays, 3))
        
        for depth in range(self.max_depth):
            if len(origins) == 0:
                break
                
            hit_points, hit_normals, surface_names, distances = self.intersect_room(origins, directions)
            viewer_hit = self.check_viewer_intersection(origins, hit_points)
            
            # Accumulate contributions and hotspots
            screen_mask = surface_names == 'screen'
            if np.any(screen_mask):
                for surf_key in screen_irradiance.keys():
                    last_mask = last_surface == surf_key
                    combined = screen_mask & last_mask
                    screen_irradiance[surf_key] += np.sum(throughput[combined])
                    
                    # Update hotspots
                    if np.any(combined):
                        pts = last_hit_point[combined]
                        w = throughput[combined]
                        self._update_heatmap(surf_key, pts, w)
                
                viewer_mask = viewer_hit
                for surf_key in viewer_radiance.keys():
                    last_mask = last_surface == surf_key
                    combined = viewer_mask & last_mask
                    viewer_radiance[surf_key] += np.sum(throughput[combined])
            
            # Continue non-screen hits
            continue_mask = surface_names != 'screen'
            if not np.any(continue_mask):
                break
            
            cont_origins = hit_points[continue_mask]
            cont_normals = hit_normals[continue_mask]
            cont_surfaces = surface_names[continue_mask]
            cont_throughput = throughput[continue_mask].copy()
            cont_last_surface = last_surface[continue_mask]
            cont_last_hit_point = last_hit_point[continue_mask].copy()
            
            # Update last surface and hit point
            for i in range(len(cont_surfaces)):
                if cont_surfaces[i] in self.rho:
                    cont_last_surface[i] = cont_surfaces[i]
                    cont_last_hit_point[i] = hit_points[continue_mask][i]
            
            # Apply surface reflectance
            for surf in ['left', 'right', 'ceiling', 'floor', 'front', 'back']:
                if surf in self.rho:
                    mask = cont_surfaces == surf
                    cont_throughput[mask] *= self.rho[surf]
            
            # Generate new directions
            new_directions = np.zeros_like(cont_origins)
            for i, normal in enumerate(cont_normals):
                new_directions[i] = self.cosine_weighted_hemisphere(normal, 1)[0]
            
            # Russian roulette
            if depth >= 3:
                survival_prob = np.minimum(0.95, cont_throughput)
                survive = np.random.random(len(cont_throughput)) < survival_prob
                cont_throughput[survive] /= np.maximum(survival_prob[survive], 1e-10)
                cont_throughput[~survive] = 0
                
                alive = cont_throughput > 0
                if not np.any(alive):
                    break
                cont_origins = cont_origins[alive]
                new_directions = new_directions[alive]
                cont_throughput = cont_throughput[alive]
                cont_last_surface = cont_last_surface[alive]
                cont_last_hit_point = cont_last_hit_point[alive]
            
            origins = cont_origins
            directions = new_directions
            throughput = cont_throughput
            last_surface = cont_last_surface
            last_hit_point = cont_last_hit_point
        
        # Normalize
        for key in screen_irradiance:
            screen_irradiance[key] /= self.num_rays
            viewer_radiance[key] /= self.num_rays
        
        return {
            'screen_irradiance': screen_irradiance,
            'viewer_radiance': viewer_radiance,
            'heatmaps': self.heatmaps
        }
    
    def _update_heatmap(self, surface, points, weights):
        """Update heatmap for a specific surface"""
        if surface == 'back':
            u = np.clip((points[:, 1] / self.W * self.res).astype(int), 0, self.res-1)
            v = np.clip((points[:, 2] / self.H * self.res).astype(int), 0, self.res-1)
            np.add.at(self.heatmaps['back'], (v, u), weights)
        elif surface == 'left':
            u = np.clip((points[:, 0] / self.L * self.res).astype(int), 0, self.res-1)
            v = np.clip((points[:, 2] / self.H * self.res).astype(int), 0, self.res-1)
            np.add.at(self.heatmaps['left'], (v, u), weights)
        elif surface == 'right':
            u = np.clip((points[:, 0] / self.L * self.res).astype(int), 0, self.res-1)
            v = np.clip((points[:, 2] / self.H * self.res).astype(int), 0, self.res-1)
            np.add.at(self.heatmaps['right'], (v, u), weights)
        elif surface == 'floor':
            u = np.clip((points[:, 0] / self.L * self.res).astype(int), 0, self.res-1)
            v = np.clip((points[:, 1] / self.W * self.res).astype(int), 0, self.res-1)
            np.add.at(self.heatmaps['floor'], (v, u), weights)
        elif surface == 'ceiling':
            u = np.clip((points[:, 0] / self.L * self.res).astype(int), 0, self.res-1)
            v = np.clip((points[:, 1] / self.W * self.res).astype(int), 0, self.res-1)
            np.add.at(self.heatmaps['ceiling'], (v, u), weights)
        elif surface == 'front':
            u = np.clip((points[:, 1] / self.W * self.res).astype(int), 0, self.res-1)
            v = np.clip((points[:, 2] / self.H * self.res).astype(int), 0, self.res-1)
            np.add.at(self.heatmaps['front'], (v, u), weights)


# ============================================================
# 3D VISUALIZATION HELPER
# ============================================================
def generate_hotspot_traces(heatmaps, L, W, H, res):
    custom_colorscale = [
        [0.0, "#0a0014"], [0.2, "#3b0066"], [0.5, "#d94b00"], 
        [0.8, "#ff9900"], [1.0, "#ffff00"]
    ]
    all_heat = np.concatenate([hm.flatten() for hm in heatmaps.values()])
    max_val = np.max(all_heat) if np.max(all_heat) > 0 else 1.0

    traces = []
    def add_trace(name, X, Y, Z, C):
        traces.append(go.Scatter3d(
            x=X.flatten(), y=Y.flatten(), z=Z.flatten(),
            mode='markers',
            marker=dict(
                size=6, color=C.flatten(), colorscale=custom_colorscale,
                cmin=0, cmax=max_val, opacity=0.9, 
                colorbar=dict(title="Return Energy", x=1.02, len=0.75)
            ),
            name=name, hoverinfo='skip'
        ))

    # Back wall (x=L)
    y = np.linspace(0, W, res); z = np.linspace(0, H, res)
    Y, Z = np.meshgrid(y, z); X = np.full_like(Y, L - 0.02)
    add_trace('Back Wall', X, Y, Z, heatmaps['back'])

    # Left wall (y=0)
    x = np.linspace(0, L, res); z = np.linspace(0, H, res)
    X, Z = np.meshgrid(x, z); Y = np.full_like(X, 0.02)
    add_trace('Left Wall', X, Y, Z, heatmaps['left'])

    # Right wall (y=W)
    Y = np.full_like(X, W - 0.02)
    add_trace('Right Wall', X, Y, Z, heatmaps['right'])

    # Floor (z=0)
    x = np.linspace(0, L, res); y = np.linspace(0, W, res)
    X, Y = np.meshgrid(x, y); Z = np.full_like(X, 0.02)
    add_trace('Floor', X, Y, Z, heatmaps['floor'])

    # Ceiling (z=H)
    Z = np.full_like(X, H - 0.02)
    add_trace('Ceiling', X, Y, Z, heatmaps['ceiling'])

    # Front wall (x=0)
    y = np.linspace(0, W, res); z = np.linspace(0, H, res)
    Y, Z = np.meshgrid(y, z); X = np.full_like(Y, 0.02)
    add_trace('Front Wall', X, Y, Z, heatmaps['front'])

    return traces


# ============================================================
# STREAMLIT APP
# ============================================================
st.set_page_config(page_title="Home Theater Light Tracer", layout="wide")
st.title("🎬 Physically Accurate 3D Home Theater Light Tracer")
st.markdown("Swipe the 3D model to rotate. Use sliders to change parameters.")

with st.sidebar:
    st.header("⚙️ Room Dimensions (m)")
    L = st.slider("Length", 3.0, 10.0, 4.5, 0.1)
    W = st.slider("Width", 2.0, 8.0, 3.6, 0.1)
    H = st.slider("Height", 2.0, 4.0, 2.7, 0.1)
    
    st.header("📺 Screen Size (m)")
    sw = st.slider("Width", 1.0, 4.0, 2.4, 0.1)
    sh = st.slider("Height", 0.5, 2.5, 1.35, 0.05)
    
    st.header("🎨 Surface Reflectance")
    screen_ref = st.slider("Screen", 0.5, 1.0, 1.0, 0.05)
    left_ref = st.slider("Left Wall", 0.0, 0.8, 0.15, 0.01)
    right_ref = st.slider("Right Wall", 0.0, 0.8, 0.15, 0.01)
    ceil_ref = st.slider("Ceiling", 0.0, 0.9, 0.10, 0.01)
    floor_ref = st.slider("Floor", 0.0, 0.5, 0.08, 0.01)
    front_ref = st.slider("Front Wall", 0.0, 0.8, 0.15, 0.01)
    back_ref = st.slider("Back Wall", 0.0, 0.8, 0.20, 0.01)
    
    st.header("👁️ Viewer Position")
    vx = st.slider("Viewer X", 0.0, L, L * 0.75, 0.1)
    vy = st.slider("Viewer Y", 0.0, W, W / 2, 0.1)
    vz = st.slider("Viewer Z", 0.5, H, H * 0.45, 0.1)
    
    st.header("🚀 Simulation")
    rays = st.slider("Ray Count", 1000, 50000, 10000, 1000)
    depth = st.slider("Max Bounces", 1, 15, 10, 1)
    show_hotspots = st.checkbox("🔥 Show Hot Spots", value=True)
    
    run_sim = st.button("🔄 Run Simulation", type="primary", use_container_width=True)

# 3D Visualization
fig = go.Figure()

# Room wireframe
v = [[0,0,0], [L,0,0], [L,W,0], [0,W,0], [0,0,H], [L,0,H], [L,W,H], [0,W,H]]
e = [(0,1),(1,2),(2,3),(3,0), (4,5),(5,6),(6,7),(7,4), (0,4),(1,5),(2,6),(3,7)]
for i, j in e:
    fig.add_trace(go.Scatter3d(x=[v[i][0], v[j][0]], y=[v[i][1], v[j][1]], z=[v[i][2], v[j][2]], 
                               mode='lines', line=dict(color='gray', width=2), hoverinfo='skip'))

# Screen
y1, y2 = W/2 - sw/2, W/2 + sw/2
z1, z2 = H/2 - sh/2, H/2 + sh/2
fig.add_trace(go.Mesh3d(x=[0, 0, 0, 0], y=[y1, y2, y2, y1], z=[z1, z1, z2, z2],
                        i=[0, 0], j=[1, 2], k=[2, 3],
                        color='lightblue', opacity=0.8, name='Screen'))

# Projector
proj_pos = (L * 0.75, W/2, H * 0.85)
fig.add_trace(go.Scatter3d(x=[proj_pos[0]], y=[proj_pos[1]], z=[proj_pos[2]], mode='markers', 
                           marker=dict(size=6, color='red', symbol='diamond'), name='Projector'))

# Viewer
fig.add_trace(go.Scatter3d(x=[vx], y=[vy], z=[vz], mode='markers', 
                           marker=dict(size=6, color='green'), name='Viewer'))

# Run simulation
if run_sim:
    with st.spinner(f"Tracing {rays:,} rays..."):
        tracer = PhysicallyAccurateRayTracer(
            room_dims=(L, W, H),
            screen_size=(sw, sh),
            reflectances={
                'screen': screen_ref,
                'left': left_ref,
                'right': right_ref,
                'ceiling': ceil_ref,
                'floor': floor_ref,
                'front': front_ref,
                'back': back_ref
            },
            viewer_pos=(vx, vy, vz),
            num_rays=rays,
            max_depth=depth
        )
        
        results = tracer.trace()
        st.session_state['results'] = results

# Display results
if 'results' in st.session_state:
    res = st.session_state['results']
    
    st.success("Simulation Complete!")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Screen-Return Irradiance")
        irr = res['screen_irradiance']
        total_irr = sum(irr.values())
        st.metric("Total Return", f"{total_irr*100:.4f}%")
        
        for surface, val in irr.items():
            pct = (val / total_irr * 100) if total_irr > 0 else 0
            st.markdown(f"**{surface.capitalize()}**: {val:.6f} ({pct:.1f}%)")
    
    with col2:
        st.subheader("👁️ Viewer-Directed Radiance")
        rad = res['viewer_radiance']
        total_rad = sum(rad.values())
        st.metric("Total Glare", f"{total_rad*100:.6f}%")
        
        for surface, val in rad.items():
            pct = (val / total_rad * 100) if total_rad > 0 else 0
            st.markdown(f"**{surface.capitalize()}**: {val:.8f} ({pct:.1f}%)")
    
    # Add hotspots to 3D view
    if show_hotspots:
        hotspot_traces = generate_hotspot_traces(res['heatmaps'], L, W, H, 15)
        for t in hotspot_traces:
            fig.add_trace(t)
    
    st.info("💡 **Hotspot Map:** Yellow/orange zones show where light is bouncing back to wash out your screen. Treat these areas with dark paint or acoustic panels.")

# Layout
fig.update_layout(
    scene=dict(xaxis_title='Length (X)', yaxis_title='Width (Y)', zaxis_title='Height (Z)',
               aspectmode='cube', camera=dict(eye=dict(x=1.5, y=1.5, z=1.0))),
    margin=dict(l=0, r=0, t=30, b=0),
    height=600
)
st.plotly_chart(fig, use_container_width=True)
